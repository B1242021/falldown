"""命令行：
falldown-cli detect <video>          - 跑已录视频
falldown-cli stream --source <url>   - 实时流 (摄像头 / RTSP / HTTP)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2

from falldown_cascade.cascade import FallCascade, FallEvent
from falldown_cascade.notifiers import WebhookNotifier
from falldown_cascade.pose import YoloPoseProvider
from falldown_cascade.posec3d import PoseC3DClassifier
from falldown_cascade._console import enable_utf8_stdio


def _build_notifier(args: argparse.Namespace) -> WebhookNotifier | None:
    """若 --webhook-url 有填，建立即時 JSON 通報器。"""
    url = getattr(args, "webhook_url", None) or ""
    if not url:
        return None
    extra: dict = {}
    if getattr(args, "elder_id", None):
        extra["elder_id"] = args.elder_id
    if getattr(args, "camera_id", None):
        extra["camera_id"] = args.camera_id
    secret = getattr(args, "webhook_secret", None) or None
    notifier = WebhookNotifier(
        url=url,
        secret=secret,
        extra_fields=extra or None,
    )
    print(f"[webhook] POST alarms -> {url}" + (f" elder={args.elder_id}" if args.elder_id else ""))
    return notifier


def _flush_webhook(notifier: WebhookNotifier | None, args: argparse.Namespace) -> None:
    if notifier is None or not getattr(args, "webhook_url", ""):
        return
    notifier.flush(timeout=8.0)


def _add_webhook_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--webhook-url",
        default="",
        help="跌倒告警立刻 POST JSON 到此 URL（例: http://127.0.0.1:8787/api/alarm）",
    )
    parser.add_argument(
        "--webhook-secret",
        default="",
        help="可選 HMAC secret，對應接收端 X-Falldown-Signature",
    )
    parser.add_argument("--elder-id", default="", help="交接欄位，寫入 JSON elder_id")
    parser.add_argument("--camera-id", default="", help="交接欄位，寫入 JSON camera_id")


def _annotate(frame, ev: FallEvent, color):
    x1, y1, x2, y2 = (int(v) for v in ev.bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = (
        f"id={ev.track_id} conf={ev.bbox_confidence:.2f} "
        f"streak={ev.bbox_streak} still={ev.stillness_frames}"
    )
    if ev.stgcn_action:
        label += f" | {ev.stgcn_action} {ev.stgcn_confidence:.2f}"
        if ev.stgcn_downgraded:
            label += " (downgraded)"
    cv2.putText(
        frame, label, (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
    )
    if ev.is_alarm:
        cv2.putText(
            frame,
            "FALL ALARM",
            (x1, y2 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )


def _infer_scale(w: int, h: int, max_side: int) -> float:
    """手機 4K 直式等超高解析度會讓 YOLO 漏检；縮到 max_side 可大幅提升召回。"""
    if max_side <= 0:
        return 1.0
    long_side = max(w, h)
    if long_side <= max_side:
        return 1.0
    return max_side / float(long_side)


def cmd_detect(args: argparse.Namespace) -> int:
    pose_provider = None
    stgcn_classifier = None
    if not args.no_stgcn:
        pose_provider = YoloPoseProvider(model=args.pose_model)
        stgcn_classifier = PoseC3DClassifier()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        print(f"无法打开视频: {args.video}")
        return 1
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    max_side = int(getattr(args, "max_side", 1280) or 0)
    scale = _infer_scale(src_w, src_h, max_side)
    w = max(1, int(round(src_w * scale)))
    h = max(1, int(round(src_h * scale)))

    # 60fps 手機片：預設 stillness=25 只約 0.4 秒；依幀率拉到約 1 秒（呼叫端有顯式設就不改）
    stillness = args.stillness
    if getattr(args, "auto_stillness", True) and fps > 35 and stillness == 25:
        stillness = max(25, int(round(fps * 1.0)))

    notifier = _build_notifier(args)
    cascade = FallCascade(
        bbox_model=args.model,
        bbox_conf=args.bbox_conf,
        bbox_streak=args.streak,
        stillness_frames=stillness,
        motion_threshold=args.motion,
        pose_kpts_provider=pose_provider,
        stgcn_classifier=stgcn_classifier,
        stgcn_downgrade_actions=None,
        stgcn_downgrade_min_conf=0.3,
        notifier=notifier,
    )

    out_path = args.output or args.video.with_suffix(".cascade.mp4")
    log_path = out_path.with_suffix(".events.json")
    writer = None
    if not args.no_write:
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    print(f"输入: {args.video} {src_w}x{src_h} {fps}fps {total} 帧")
    if scale < 1.0:
        print(f"缩放: {w}x{h} (max_side={max_side}) — 手機高解析度必須縮，否則容易 0 alarm")
    print(
        f"参数: bbox_conf={args.bbox_conf} streak={args.streak} "
        f"stillness={stillness} motion={args.motion}"
    )

    all_events: list[FallEvent] = []
    alarms: list[FallEvent] = []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if scale < 1.0:
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            ts = frame_idx / fps
            events = cascade.update_frame(frame, frame_idx, ts)
            for ev in events:
                all_events.append(ev)
                if ev.is_alarm:
                    alarms.append(ev)
                    print(
                        f"  [ALARM] frame={ev.frame_idx} t={ev.timestamp:.2f}s "
                        f"track={ev.track_id} conf={ev.bbox_confidence:.2f} "
                        f"streak={ev.bbox_streak} still={ev.stillness_frames}"
                    )

            if writer is not None:
                for ev in events:
                    color = (
                        (0, 0, 255)
                        if ev.is_alarm
                        else (0, 165, 255)
                        if ev.bbox_streak >= cascade._bbox_streak
                        else (0, 200, 0)
                    )
                    _annotate(frame, ev, color)
                cv2.putText(
                    frame,
                    f"f={frame_idx} t={ts:.1f}s alarms={len(alarms)}",
                    (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                writer.write(frame)
    finally:
        # 任意中途异常都要释放 capture / writer, 否则句柄泄漏
        cap.release()
        if writer is not None:
            writer.release()

    print(f"\n=== 汇总 ===\n帧数: {frame_idx}  事件: {len(all_events)}  ALARM: {len(alarms)}")
    log_path.write_text(
        json.dumps(
            {
                "video": str(args.video),
                "frames": frame_idx,
                "alarm_count": len(alarms),
                "alarms": [
                    {k: v for k, v in ev.__dict__.items() if k != "bbox_history"} for ev in alarms
                ],
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"日志: {log_path}")
    if writer is not None:
        print(f"标注视频: {out_path}")
    _flush_webhook(notifier, args)
    return 0


def _parse_source(s: str):
    """解析 stream source: 数字 → 摄像头 index, 其他 → 字符串 (URL / 路径)。"""
    if s.isdigit():
        return int(s)
    return s


def cmd_stream(args: argparse.Namespace) -> int:
    """摄像头 / RTSP / HTTP 视频流实时检测, cv2 窗口显示标注。"""
    # RTSP 传输 (ffmpeg backend)。与 runtime.py 对齐: 去掉 nobuffer/low_delay/
    # max_delay — 这些会让 ffmpeg 在单个 UDP 丢包/乱序时就让 read() 返回 False、
    # 杀掉本来好端端的会话; 监控场景容忍 ~500ms 延迟, 不需要这种激进设置。
    # 公网/不可信网络可在外部覆盖为 TCP:
    #   OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|stimeout;5000000"
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "rtsp_transport;udp",
    )

    # 构建 cascade (PoseC3D NTU60 时序分类 + 开放降级 + fall_prob 兜底)
    # tsstg (GajuuzZ ST-GCN) 已于 2026-05-12 下线 — 实测 FP 过滤率仅 6% (vs PoseC3D 59%) 且无 License
    pose_provider = None
    stgcn_classifier = None
    if not args.no_stgcn:
        pose_provider = YoloPoseProvider(model=args.pose_model)
        stgcn_classifier = PoseC3DClassifier()
    downgrade_actions = None
    downgrade_min_conf = 0.3

    cascade = FallCascade(
        bbox_model=args.model,
        bbox_conf=args.bbox_conf,
        bbox_streak=args.streak,
        stillness_frames=args.stillness,
        motion_threshold=args.motion,
        pose_kpts_provider=pose_provider,
        stgcn_classifier=stgcn_classifier,
        stgcn_downgrade_actions=downgrade_actions,
        stgcn_downgrade_min_conf=downgrade_min_conf,
        stgcn_fall_prob_veto_floor=0.005,
        notifier=_build_notifier(args),
    )

    src = _parse_source(args.source)
    backend = cv2.CAP_FFMPEG if isinstance(src, str) and "://" in src else cv2.CAP_ANY
    print(f"[stream] 打开 {src!r} (backend={backend})...")
    cap = cv2.VideoCapture(src, backend)
    if not cap.isOpened():
        print(f"无法打开源: {src}")
        return 1
    # 降低缓冲 (cv2 6.x: BUFFERSIZE 需在 open 之后设置)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    print(f"[stream] {w}x{h} @ {fps:.1f}fps")
    print(
        f"[参数] bbox_conf={args.bbox_conf} streak={args.streak} "
        f"stillness={args.stillness} motion={args.motion} "
        f"classifier={'PoseC3D' if not args.no_stgcn else 'OFF'}"
    )
    print("按 Q 或 Esc 退出；Ctrl+C 强制终止")

    # ALARM 叠加: 记录最近 alarm 帧号, 在屏幕显示红色横幅 2 秒
    alarm_banner_until = 0.0
    last_alarm_info = ""

    frame_idx = 0
    alarms_total = 0
    t_start = time.time()
    fps_smooth = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[stream] 断流 / 结束")
                break
            frame_idx += 1
            ts = (time.time() - t_start) if args.use_walltime else frame_idx / fps

            events = cascade.update_frame(frame, frame_idx, ts)
            for ev in events:
                if ev.is_alarm:
                    alarms_total += 1
                    info = f"frame={frame_idx} track={ev.track_id} conf={ev.bbox_confidence:.2f}"
                    if ev.stgcn_action:
                        info += f" stgcn={ev.stgcn_action}({ev.stgcn_fall_prob:.2f})"
                    last_alarm_info = info
                    alarm_banner_until = time.time() + 2.0
                    print(f"  [ALARM #{alarms_total}] {info}")

            # 标注
            for ev in events:
                if ev.track_alarmed or ev.is_alarm:
                    color = (0, 0, 255)
                elif ev.bbox_streak >= args.streak:
                    color = (0, 165, 255)
                else:
                    color = (0, 200, 0)
                _annotate(frame, ev, color)

            # 状态条
            elapsed = time.time() - t_start
            if elapsed > 0:
                fps_smooth = 0.9 * fps_smooth + 0.1 * (frame_idx / elapsed)
            cv2.putText(
                frame,
                f"f={frame_idx} render_fps={fps_smooth:.1f} alarms={alarms_total}",
                (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            # ALARM 横幅
            if time.time() < alarm_banner_until:
                cv2.rectangle(frame, (0, 0), (w, 45), (0, 0, 200), -1)
                cv2.putText(
                    frame,
                    f"FALL ALARM  {last_alarm_info}",
                    (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("falldown-cascade [Q to quit]", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    except KeyboardInterrupt:
        print("\n[stream] 用户中断")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    print(
        f"\n=== 汇总 ===\n帧数: {frame_idx}  "
        f"用时: {elapsed:.1f}s  平均 fps: {frame_idx / max(elapsed, 0.01):.1f}  "
        f"ALARM: {alarms_total}"
    )
    return 0


def main() -> int:
    enable_utf8_stdio()
    p = argparse.ArgumentParser(prog="falldown-cli")
    sub = p.add_subparsers(dest="cmd", required=True)

    pd = sub.add_parser("detect", help="对视频跑跌倒检测")
    pd.add_argument("video", type=Path)
    pd.add_argument("-o", "--output", type=Path, default=None)
    pd.add_argument("--model", default="falldown.pt")
    pd.add_argument("--bbox-conf", type=float, default=0.25)
    pd.add_argument("--streak", type=int, default=5)
    pd.add_argument(
        "--stillness",
        type=int,
        default=25,
        help="静止确认帧数（默认 25 ≈ 1s @ 25fps，与 20 视频基准一致）",
    )
    pd.add_argument("--motion", type=float, default=0.10)
    pd.add_argument(
        "--pose-model",
        default="yolo26n-pose.pt",
        help="YOLO-pose 权重（首次由 ultralytics 自动下载）",
    )
    pd.add_argument(
        "--no-stgcn",
        action="store_true",
        help="关闭 ST-GCN 回溯验证，bbox-only 模式（省 pose+ST-GCN 开销）",
    )
    pd.add_argument("--no-write", action="store_true")
    pd.add_argument(
        "--max-side",
        type=int,
        default=1280,
        help="長邊超過此值會等比縮小再偵測（手機 4K 直式建議 720~1280；0=不縮）",
    )
    _add_webhook_args(pd)
    pd.set_defaults(func=cmd_detect, auto_stillness=True)

    # ── stream: 实时视频流 ──
    ps = sub.add_parser("stream", help="接入摄像头 / RTSP / HTTP 实时流并显示检测")
    ps.add_argument(
        "--source",
        required=True,
        help="视频源: 0 (内置摄像头) / rtsp://user:pass@host/... / http://...",
    )
    ps.add_argument("--model", default="falldown.pt", help="bbox 检测器权重")
    ps.add_argument("--pose-model", default="yolo26n-pose.pt")
    ps.add_argument("--bbox-conf", type=float, default=0.25)
    ps.add_argument("--streak", type=int, default=5)
    ps.add_argument("--stillness", type=int, default=25)
    ps.add_argument("--motion", type=float, default=0.10)
    ps.add_argument(
        "--no-stgcn", action="store_true", help="关闭 ST-GCN, 只走 bbox 触发 (最低延迟)"
    )
    ps.add_argument(
        "--use-walltime", action="store_true", help="用墙钟作 timestamp (RTSP 帧率不稳时推荐)"
    )
    _add_webhook_args(ps)
    ps.set_defaults(func=cmd_stream)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
