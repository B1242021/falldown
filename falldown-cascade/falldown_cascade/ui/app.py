"""
Gradio Web UI

单一「检测」入口 (MultimodalTextbox 收 图片/视频/路径/RTSP/摄像头, 按扩展名/协议自动路由)
+ 多路监控 + 帮助。

右侧输出面板 (_build_output_panel), 3 子 tab:
  - 📺 实时: RTSP 走 go2rtc WebRTC 预览 (服务端零推帧); 文件/摄像头走 gr.Image 流。
  - 📷 截图: 截图廊 (点开放大)。
  - ⏯ 回放: 可点击截图廊 + 2s 播放器 (默认隐藏, 点某张截图才出现并播它的 2s 片段)。
  下方: 状态行 + ALARM 明细 (gr.HTML 自渲染表, 流式下能完整长行)。
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from falldown_cascade.cascade import FallCascade
from falldown_cascade.ui.runtime import (
    _StreamGrabber,
    _FileGrabber,
    _AlarmRecorder,
    _Processor,
    draw_events,
    AlarmClip,
)
from falldown_cascade.ui.config_schema import (
    StreamConfig,
    WebhookConfig,
    load_config,
    save_config,
)
from falldown_cascade.ui.multistream import StreamManager
from falldown_cascade.notifiers import Notifier, WebhookNotifier
from falldown_cascade.go2rtc import Go2rtcManager, sanitize_stream_name


# 输出目录：项目根 / outputs（告警截图 + 2s 片段）。已在 .gitignore 忽略，不入仓。
_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"
_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
_DEFAULT_MULTISTREAM_OUTPUT_DIR = _OUTPUT_DIR / "multistream"


def _resolve_multistream_output_dir(cfg_output_dir: str | None = None) -> Path:
    """优先用 cfg.ui.output_dir, 空/无效 → 默认 ~/.cache/.../multistream。
    支持 ~ 展开。返回的目录会被创建。
    """
    raw = (cfg_output_dir or "").strip().strip('"').strip("'")
    if raw:
        p = Path(raw).expanduser()
    else:
        p = _DEFAULT_MULTISTREAM_OUTPUT_DIR
    p.mkdir(parents=True, exist_ok=True)
    return p

# falldown.pt class 0 = 跌倒 (当前 UI 只检测跌倒一类)

# CJK 字体 — cv2.putText 不渲染中文, 走 PIL。按平台顺序试, 全失败 fallback 到 PIL 默认字体。
_CJK_FONT_CANDIDATES = [
    # Windows
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    # Linux (Debian/Ubuntu 常见安装路径)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
]
_CJK_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}


def _get_cjk_font(size: int):
    if size in _CJK_FONT_CACHE:
        return _CJK_FONT_CACHE[size]
    for p in _CJK_FONT_CANDIDATES:
        try:
            font = ImageFont.truetype(p, size)
            _CJK_FONT_CACHE[size] = font
            return font
        except OSError:
            continue
    _CJK_FONT_CACHE[size] = ImageFont.load_default()
    return _CJK_FONT_CACHE[size]


# 重量级模型单例（搬到 _shared_models 以便 multistream / app 共享，避免循环 import）
from falldown_cascade.ui._shared_models import (  # noqa: E402
    shared_bbox_model as _shared_bbox_model,
    shared_pose_and_stgcn as _shared_pose_and_stgcn,
)


_LIVE_CASCADE = None  # detect tab 当前在跑的 cascade; 让 4 个参数滑块能实时调参(无需停掉重开)


def _set_live_cascade(c) -> None:
    """登记当前在跑的 cascade, 供滑块 .release 实时改阈值。"""
    global _LIVE_CASCADE
    _LIVE_CASCADE = c


def _clear_live_cascade(c) -> None:
    """只在登记的还是自己时才注销 (避免清掉后一次运行刚登记的 cascade)。"""
    global _LIVE_CASCADE
    if _LIVE_CASCADE is c:
        _LIVE_CASCADE = None


def _live_param_setter(attr: str, cast):
    """生成 slider.release 回调: 把新值实时写到正在跑的 cascade 的 attr (下一帧即生效)。
    没在跑 (None) 就静默忽略。这些属性是每帧直接读的简单标量, UI 线程写/处理线程读无需锁。"""

    def _cb(v):
        c = _LIVE_CASCADE
        if c is not None and v is not None:
            try:
                setattr(c, attr, cast(v))
            except (TypeError, ValueError):
                pass

    return _cb


def _get_cascade(bbox_conf, streak, stillness, motion, enable_stgcn: bool = True):
    pose, stgcn, is_posec3d = _shared_pose_and_stgcn(enable_stgcn)
    # PoseC3D NTU60 开放降级模式 (tsstg 白名单已废)
    downgrade_actions = None
    downgrade_min_conf = 0.3
    return FallCascade(
        bbox_model=_shared_bbox_model(),
        bbox_conf=bbox_conf,
        bbox_streak=streak,
        stillness_frames=stillness,
        motion_threshold=motion,
        pose_kpts_provider=pose,
        stgcn_classifier=stgcn,
        stgcn_downgrade_actions=downgrade_actions,
        stgcn_downgrade_min_conf=downgrade_min_conf,
        stgcn_fall_prob_veto_floor=0.005,
        falldown_class_id=0,
        async_stgcn=True,  # UI 实时流: 命中后的 pose+PoseC3D 回溯丢后台线程, 不堵处理线程
    )


# ─────────────────────────────────────────────────────
#  图片检测
# ─────────────────────────────────────────────────────


def detect_image(image, bbox_conf):
    if image is None:
        return None, "请上传图片"
    label = "跌倒"
    # Gradio type="numpy" 给 RGB，YOLO/ultralytics 对 numpy 输入按 BGR 处理，必须转一下
    frame_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cascade = _get_cascade(bbox_conf, streak=1, stillness=0, motion=1.0, enable_stgcn=False)
    # 单图检测走带人体门控的入口: 不罩 COCO person 的 fall 框当场丢。
    dets = cascade.detect_fall_boxes(frame_bgr)
    # image 是 RGB ndarray;cv2 框 + PIL 中文文字 (cv2.putText 不支持中文)
    annotated = image.copy()
    for bbox, _ in dets:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)  # RGB 红
    if dets:
        pil = Image.fromarray(annotated)
        draw = ImageDraw.Draw(pil)
        font = _get_cjk_font(20)
        for bbox, conf in dets:
            x1, y1, _, _ = (int(v) for v in bbox)
            draw.text((x1, max(0, y1 - 24)), f"{label} {conf:.2f}", fill=(255, 0, 0), font=font)
        annotated = np.array(pil)
    if not dets:
        msg = f"未检测到 {label}"
    else:
        lines = [f"检测到 {len(dets)} 个 {label} 框："]
        for bbox, conf in dets:
            lines.append(
                f"  - conf={conf:.3f}  bbox=[{bbox[0]:.0f},{bbox[1]:.0f},"
                f"{bbox[2]:.0f},{bbox[3]:.0f}]"
            )
        msg = "\n".join(lines)
    return annotated, msg


# ─────────────────────────────────────────────────────
#  统一核心 (三个 tab 共用)
# ─────────────────────────────────────────────────────


def _clips_to_table_html(clips: list[AlarmClip]) -> str:
    """把 AlarmClip list 渲染成 HTML 表格。

    用 gr.HTML 而非 gr.Dataframe: 后者在流式 yield 下前端不"长行"(只渲染首次的行数),
    截图廊同源数据却能长到 N —— 所以明细表改成自渲染 HTML, 与截图廊保持一致地显示全部告警。
    """
    if not clips:
        return "<div style='opacity:.55;padding:6px 2px'>（暂无告警）</div>"
    from html import escape

    th = "".join(
        f"<th style='text-align:left;padding:5px 12px;border-bottom:2px solid #e5e7eb;"
        f"white-space:nowrap'>{escape(h)}</th>"
        for h in _EVENT_HEADERS
    )
    trs = []
    for c in clips:
        cells = [
            str(c.frame_idx),
            f"{c.timestamp:.2f}",
            f"{c.bbox_confidence:.3f}",
            c.stgcn_action or "-",
            f"{c.stgcn_fall_prob:.3f}" if c.stgcn_action else "-",
            c.screenshot_path.name,
        ]
        tds = "".join(
            f"<td style='padding:5px 12px;border-bottom:1px solid #f0f0f0;"
            f"white-space:nowrap'>{escape(str(v))}</td>"
            for v in cells
        )
        trs.append(f"<tr>{tds}</tr>")
    return (
        "<div style='font-weight:600;margin-bottom:6px'>ALARM 明细</div>"
        "<div style='overflow:auto;max-height:260px'>"
        "<table style='border-collapse:collapse;width:100%;font-size:13px'>"
        f"<thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"
    )


def _clips_to_gallery(clips: list[AlarmClip]) -> list:
    """截图 + caption, 给 gr.Gallery。"""
    return [
        (str(c.screenshot_path), f"f={c.frame_idx} t={c.timestamp:.1f}s {c.stgcn_action or ''}")
        for c in clips
    ]


def _clips_to_clip_paths(clips: list[AlarmClip]) -> list[str | None]:
    """与 _clips_to_gallery 严格同序: 每个 clip 的 2s mp4 路径 (还没落盘 → None)。
    回放走「点截图缩略图」: gallery.select 给出 index, 按 index 取这里的路径喂播放器。
    不过滤 (None 占位), 保证 gallery 第 i 张 ⇄ clip_paths[i] 一一对齐。"""
    return [str(c.clip_path) if c.clip_path.exists() else None for c in clips]


def _run_pipeline(
    grabber,
    cascade,
    fps: float,
    size: tuple[int, int],
    output_prefix: str,
    out_video_path: Path | None,
    streak_threshold: int,
    status_prefix: str = "",
    live: bool = False,
    headless: bool = False,
):
    """统一流水线生成器。三个 tab (文件上传 / 本地路径 / RTSP) 共享。

    live=True (RTSP 实时流): 显示与推理解耦 —— 画面直接走 grabber 的原始帧
    (源帧率, 顺滑), 框用 processor 的最新 events 叠加 (滞后 ~60ms)。避免画面
    被 proc fps 卡住发涩。检测/录制仍由 processor 全速跑, 不受影响。
    live=False (文件): 用 processor 标注帧, 按帧写出完整视频。

    yield (annotated_rgb_frame | None, status_md, table_html, gallery_items, gallery_items,
           clip_paths)  # 两个 gallery_items: 截图廊+回放廊(内容一致); clip_paths 喂回放 State

    UI yield 做两件保护措施 (不影响处理 fps, 只保证 Gradio 服务器不被卡死):
      - 最大 **20 fps** 向浏览器推帧 (50ms 间隔) -- 处理线程仍按最快速度跑
      - **宽度 > 960 的帧缩放到 960** 再编码 -- 大幅降低 JPEG 序列化成本
    这两条 Gradio 官方推荐做法, 解决 image streaming 时 tab 切不过去 / UI 卡住。
    """
    recorder = _AlarmRecorder(_OUTPUT_DIR, fps, size, prefix=output_prefix)
    processor = _Processor(grabber, cascade, recorder, streak_threshold, annotate=not live)
    processor.start()

    # 如果需要写完整标注视频 (file 模式), 开一个 writer
    writer = None
    if out_video_path is not None:
        writer = cv2.VideoWriter(
            str(out_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            size,
        )
    last_annotated = None
    last_yielded_idx = -1
    last_yield_time = 0.0
    fps_samples: list = []  # (t, idx, frames_processed) 滑动窗口, 算实时 fps (累计平均会被启动/预热长期拖低)
    FPS_WINDOW = 3.0
    last_clips_n = -1  # 告警组件(表格/截图廊)只在 clips 数变化时才重建下发, 见下方 yield
    cur_clip_paths: list = []  # 与 gallery 同序的 2s mp4 路径, 点图回放用
    # 推帧上限: headless (WebRTC 由 go2rtc 在浏览器解码, 服务端不推帧) 只更新状态, 5fps
    # 足够且最省 CPU; live camera 30fps 顺滑; file 20fps。
    MIN_YIELD_INTERVAL = 0.2 if headless else (0.033 if live else 0.05)
    MAX_PREVIEW_WIDTH = 960  # 预览最大宽度, 超过缩放

    _set_live_cascade(cascade)  # 登记: 让 4 个参数滑块能实时改本次运行的阈值 (无需停掉重开)
    try:
        while True:
            # 等 processor 消费完 grabber 的最后一帧
            if grabber.is_stopped and processor.read_latest() is None:
                break

            if headless:
                # 显示交给 go2rtc WebRTC (浏览器解码) → 服务端完全不推帧, 只更新状态/告警,
                # 把 CPU 全留给检测线程。
                proc = processor.read_latest()
                if proc is None:
                    if grabber.is_stopped:
                        break
                    time.sleep(0.02)
                    continue
                idx = proc[0]
            elif live:
                # camera 等无 WebRTC: 画面走 grabber 原始帧 (源帧率, 顺滑),
                # 框用 processor 的最新 events 叠加 (滞后 ~60ms, 肉眼无感)。
                raw = grabber.read_latest()
                if raw is None:
                    if grabber.is_stopped:
                        break
                    time.sleep(0.01)
                    continue
                idx, raw_bgr = raw
                proc = processor.read_latest()
                events = proc[2] if proc is not None else []
            else:
                # file 模式: 用 processor 标注帧 (要按帧写出完整视频)
                latest = processor.read_latest()
                if latest is None:
                    if grabber.is_stopped:
                        break
                    time.sleep(0.01)
                    continue
                idx, annotated_bgr, events = latest
                last_annotated = annotated_bgr
                if writer is not None and idx != last_yielded_idx:
                    writer.write(annotated_bgr)

            # 没出新帧 → 不重复 yield
            if idx == last_yielded_idx and not grabber.is_stopped:
                time.sleep(0.02 if headless else (0.005 if live else 0.01))
                continue
            # 限 UI yield 帧率 (处理线程不受影响), 让 Gradio 服务器有余力
            # 处理其他 WebSocket 事件 (tab 切换、页面交互)
            now = time.time()
            if now - last_yield_time < MIN_YIELD_INTERVAL and not grabber.is_stopped:
                time.sleep(0.01 if headless else 0.003)
                continue
            last_yield_time = now
            last_yielded_idx = idx

            if headless:
                rgb = None  # 显示走 WebRTC, 服务端不出帧
            else:
                if live:
                    # 在原始帧副本上叠框 (副本: 不污染 grabber 共享帧 / processor 推理输入)
                    display_bgr = raw_bgr.copy()
                    draw_events(display_bgr, events, streak_threshold)
                    last_annotated = display_bgr
                else:
                    display_bgr = annotated_bgr
                # 缩放预览, 降低 JPEG 编码开销
                preview = display_bgr
                h, w = preview.shape[:2]
                if w > MAX_PREVIEW_WIDTH:
                    ratio = MAX_PREVIEW_WIDTH / w
                    preview = cv2.resize(
                        preview, (MAX_PREVIEW_WIDTH, int(h * ratio)), interpolation=cv2.INTER_AREA
                    )
                rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)

            # 实时 fps: 最近 ~3s 滑动窗口, 而非累计平均 (累计平均被启动/模型预热长期拖低、失真)
            fps_samples.append((now, idx, processor.frames_processed))
            while len(fps_samples) > 1 and now - fps_samples[0][0] > FPS_WINDOW:
                fps_samples.pop(0)
            _t0, _i0, _f0 = fps_samples[0]
            _dt = max(now - _t0, 0.01)
            src_fps = (idx - _i0) / _dt
            proc_fps = (processor.frames_processed - _f0) / _dt
            # 把检测此刻真正在用的 bbox_conf 显示出来: 滑块到底有没有生效, 一眼可见(不靠嘴说)
            _live_conf = getattr(cascade, "_bbox_conf", None)
            _conf_str = f"  conf **{_live_conf:.2f}**" if _live_conf is not None else ""
            status = (
                f"{status_prefix}帧 {idx}  "
                f"src **{src_fps:.1f}** fps  proc **{proc_fps:.1f}** fps  "
                f"ALARM **{len(recorder.clips)}**{_conf_str}"
            )
            # 告警相关组件(表格/截图廊)只在 clips 数变化时才重建并下发; 否则 gr.update()
            # no-op。否则每帧(5~30fps)重建+重渲染整个截图廊 → 浏览器主线程被刷爆: tab 切不动,
            # 还反过来占 UI 线程拖慢 proc。状态文字每帧更新(轻)。clip_paths 给 State, 每帧带上(廉价)。
            n_clips = len(recorder.clips)
            if n_clips != last_clips_n:
                last_clips_n = n_clips
                rows_out = _clips_to_table_html(recorder.clips)
                gallery_out = _clips_to_gallery(recorder.clips)
                cur_clip_paths = _clips_to_clip_paths(recorder.clips)
            else:
                rows_out = gr.update()
                gallery_out = gr.update()
            # gallery_out 同时喂 截图廊 + 回放廊 (内容一致); clip_paths 给回放 State
            yield (rgb, status, rows_out, gallery_out, gallery_out, cur_clip_paths)

            if grabber.is_stopped:
                # 等 processor 把剩余帧消化掉 (~2s), 期间让 recorder 的 pending 收完
                time.sleep(1.5)
                break
    finally:
        _clear_live_cascade(cascade)  # 注销: 本次运行结束, 滑块不再改这个 cascade
        processor.stop()
        grabber.stop()
        recorder.finalize()
        if writer is not None:
            writer.release()

    # 最终 yield (收尾)
    elapsed = max(time.time() - processor.t0, 0.01)
    final_status = (
        f"完成  {processor.frames_processed} 帧 / {elapsed:.1f}s  "
        f"平均 **{processor.frames_processed / elapsed:.1f}** fps  "
        f"ALARM **{len(recorder.clips)}**"
    )
    if last_annotated is not None:
        h, w = last_annotated.shape[:2]
        if w > MAX_PREVIEW_WIDTH:
            ratio = MAX_PREVIEW_WIDTH / w
            last_annotated = cv2.resize(
                last_annotated, (MAX_PREVIEW_WIDTH, int(h * ratio)), interpolation=cv2.INTER_AREA
            )
        final_rgb = cv2.cvtColor(last_annotated, cv2.COLOR_BGR2RGB)
    else:
        final_rgb = None
    g = _clips_to_gallery(recorder.clips)
    yield (
        final_rgb,
        final_status,
        _clips_to_table_html(recorder.clips),
        g,
        g,
        _clips_to_clip_paths(recorder.clips),
    )


# ─────────────────────────────────────────────────────
#  Tab handler 入口 (统一走 _run_pipeline)
# ─────────────────────────────────────────────────────


def _parse_stream_source(s: str):
    s = s.strip()
    if s.isdigit():
        return int(s)
    return s


def _empty_tuple(msg: str):
    """占位 yield (6 元): (preview_img, status, table_html, gallery_shot, gallery_play, clip_paths)"""
    return (None, f"**状态**：{msg}", "", [], [], [])


def _run_file(video_path: Path, bbox_conf, streak, stillness, motion, scope: str):
    cascade = _get_cascade(bbox_conf, streak, stillness, motion)
    grabber = _FileGrabber(str(video_path))
    if not grabber.start():
        yield _empty_tuple(grabber.error or "无法打开文件")
        return
    out_video = _OUTPUT_DIR / f"{video_path.stem}_{int(time.time())}_{scope}.mp4"
    size = (grabber.w, grabber.h)
    yield from _run_pipeline(
        grabber,
        cascade,
        grabber.fps,
        size,
        output_prefix=f"{video_path.stem}_{scope}",
        out_video_path=out_video,
        streak_threshold=streak,
    )


def detect_stream(url, bbox_conf, streak, stillness, motion):
    """RTSP / 摄像头 实时流。grabber + processor + recorder 三线程解耦。"""
    if not url:
        yield _empty_tuple("请输入流 URL 或摄像头索引 (0)")
        return
    # RTSP env 已在 runtime.py 模块级 setdefault；_StreamGrabber 内部自动 pick backend
    src = _parse_stream_source(url)
    yield (None, f"**状态**：连接 `{src}` ...", "", [], [], [])
    grabber = _StreamGrabber(src)
    if not grabber.start():
        yield _empty_tuple(grabber.error or f"无法打开 {src}")
        return
    # 实时流默认纯 bbox（关 PoseC3D 二次确认）：命中时不跑 ~700ms 回溯 → proc 不暴跌、抓帧不被饿；
    # 且实测异步 verdict 常赶不上告警判定(ST-GCN 显示 "-")、压制本就没生效。要回 FP 压制再加开关。
    cascade = _get_cascade(bbox_conf, streak, stillness, motion, enable_stgcn=False)
    size = (grabber.w, grabber.h)
    prefix = f"stream_{int(time.time())}"
    # RTSP + go2rtc 可用 → 显示走 WebRTC (浏览器解码), 服务端 headless 只检测、不推帧。
    # 与 _set_webrtc_preview 同一判据 (都按 RTSP + _get_go2rtc()), 保持一致。
    use_webrtc = (
        isinstance(src, str)
        and src.startswith(("rtsp://", "rtmp://"))
        and _get_go2rtc() is not None
    )
    yield from _run_pipeline(
        grabber,
        cascade,
        grabber.fps,
        size,
        output_prefix=prefix,
        out_video_path=None,  # 实时流不落完整文件
        streak_threshold=streak,
        live=True,
        headless=use_webrtc,
    )


_DETECT_STREAM_NAME = "falldown_detect_live"  # 检测 tab 专用 go2rtc 流名 (同一时刻只一路检测)


def _webrtc_iframe(webrtc_url: str) -> str:
    from html import escape

    return (
        f"<iframe src='{escape(webrtc_url, quote=True)}' "
        "style='width:100%; height:480px; border:0; border-radius:8px;' "
        "allow='autoplay; fullscreen' allowfullscreen></iframe>"
    )


def _set_webrtc_preview(multi_input):
    """检测 tab 点 ▶: RTSP 且 go2rtc 可用 → 把流注册给 go2rtc 显示 WebRTC iframe
    (浏览器解码, 服务端不推帧) + 隐藏 gr.Image; 否则隐藏 iframe、显示 gr.Image。
    返回 (webrtc_update, image_update)。判据与 detect_stream 的 use_webrtc 保持一致。"""
    from html import escape

    if isinstance(multi_input, dict):
        if multi_input.get("files") or multi_input.get("file"):
            return gr.update(value="", visible=False), gr.update(visible=True)
        text = multi_input.get("text") or ""
    else:
        text = str(multi_input or "")
    t = text.strip().strip('"').strip("'")
    if not t.startswith(("rtsp://", "rtmp://")):
        return gr.update(value="", visible=False), gr.update(visible=True)
    mgr = _get_go2rtc()
    if mgr is None:  # go2rtc 不可用 → 退回 gr.Image 推帧 (detect_stream 也据此走非 headless)
        return gr.update(value="", visible=False), gr.update(visible=True)
    try:
        mgr.client.add_stream(_DETECT_STREAM_NAME, t)
    except Exception as e:
        return (
            gr.update(
                value=f"<div style='color:#c0392b'>go2rtc 注册失败: {escape(str(e))}</div>",
                visible=True,
            ),
            gr.update(visible=False),
        )
    url = mgr.client.stream_webrtc_url(_DETECT_STREAM_NAME)
    return gr.update(value=_webrtc_iframe(url), visible=True), gr.update(visible=False)


def _stop_webrtc_preview():
    """检测 tab 点 ⏹: 注销 go2rtc 检测流 + 隐藏 iframe + 恢复 gr.Image。"""
    mgr = _get_go2rtc()
    if mgr is not None:
        try:
            mgr.client.remove_stream(_DETECT_STREAM_NAME)
        except Exception:
            pass
    return gr.update(value="", visible=False), gr.update(visible=True)


def detect_video_url(url, bbox_conf, streak, stillness, motion):
    if not url:
        yield _empty_tuple("请输入视频 URL")
        return
    try:
        import yt_dlp
    except ImportError:
        yield _empty_tuple("需要安装 yt-dlp: pip install yt-dlp")
        return
    tmp_dir = Path(tempfile.gettempdir()) / "falldown_cascade_dl"
    tmp_dir.mkdir(exist_ok=True)
    yield (None, f"**状态**：下载中 {url}", "", [], [], [])
    opts = {
        "format": "best[ext=mp4][height<=720]/best[height<=720]/best",
        "outtmpl": str(tmp_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_path = Path(ydl.prepare_filename(info))
    except Exception as e:
        yield _empty_tuple(f"下载失败: {e}")
        return
    yield (
        None,
        f"**状态**：下载完成, 开始处理 {video_path.name}",
        "",
        [],
        [],
        [],
    )
    yield from _run_file(video_path, bbox_conf, streak, stillness, motion, "vu")


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _detect_image_from_path(p: Path, bbox_conf):
    """读图 → 调 detect_image → yield 6-tuple 对齐 _build_output_panel。"""
    frame_bgr = cv2.imread(str(p))
    if frame_bgr is None:
        yield _empty_tuple(f"读不出图片: {p}")
        return
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    annotated, info = detect_image(frame_rgb, bbox_conf)
    yield (
        annotated,
        f"**图片检测完成**\n\n{info}",
        "",
        [],
        [],
        [],
    )


def detect_unified(multi_input, bbox_conf, streak, stillness, motion):
    """统一入口: 单一 MultimodalTextbox 收文件 (拖拽/上传/剪贴板粘贴) + 文本 (路径/URL/RTSP/摄像头)。

    multi_input 是 gr.MultimodalTextbox 的返回值: {"text": str, "files": [path, ...]}。
    优先级: 文件 > 文本。按扩展名/协议自动路由到图片单帧检测 或 视频 cascade。
    输出对齐 _build_output_panel: (img, status, table, gallery, dd, state)。"""
    if multi_input is None:
        yield _empty_tuple("请拖拽 / 粘贴 / 上传图片或视频, 或输入路径/URL/RTSP/摄像头索引")
        return
    # MultimodalTextbox 在 Gradio 4.x/5.x/6.x 返回的字段名可能是 'files' 或 'file'
    if isinstance(multi_input, dict):
        files = multi_input.get("files") or multi_input.get("file") or []
        text = multi_input.get("text") or ""
    else:
        files, text = [], str(multi_input)
    # 文件优先 (拖拽 / 上传 / 剪贴板粘贴图片)
    if files:
        p = Path(files[0] if isinstance(files, (list, tuple)) else files)
        if p.suffix.lower() in _IMAGE_EXTS:
            yield from _detect_image_from_path(p, bbox_conf)
            return
        yield from _run_file(p, bbox_conf, streak, stillness, motion, "up")
        return
    # 文本输入 (路径/URL/RTSP/摄像头索引)
    t = text.strip().strip('"').strip("'")
    if not t:
        yield _empty_tuple("请拖拽 / 粘贴 / 上传图片或视频, 或输入路径/URL/RTSP/摄像头索引")
        return
    if t.startswith(("rtsp://", "rtmp://")) or t.isdigit():
        yield from detect_stream(t, bbox_conf, streak, stillness, motion)
        return
    if t.startswith(("http://", "https://")):
        yield from detect_video_url(t, bbox_conf, streak, stillness, motion)
        return
    p = Path(t).expanduser()
    if p.exists():
        if p.suffix.lower() in _IMAGE_EXTS:
            yield from _detect_image_from_path(p, bbox_conf)
            return
        yield from _run_file(p, bbox_conf, streak, stillness, motion, "path")
        return
    yield _empty_tuple(
        f"无效输入: {t!r}\n"
        "支持: 本地路径 (图片/视频) / http(s):// URL / rtsp:// / rtmp:// / 摄像头索引 (0/1...)"
    )


# ─────────────────────────────────────────────────────
#  UI 组装
# ─────────────────────────────────────────────────────

_PARAM_DESC = """\
- **bbox conf** YOLO 跌倒置信度阈值
- **streak** 连续命中 N 帧才进静止判定
- **stillness** 静止 N 帧才报警 (~1s @25fps)
- **motion** bbox 中心位移/对角线 的"显著运动"阈值
"""


def _make_param_sliders():
    return (
        gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="bbox conf"),
        gr.Slider(1, 30, value=1, step=1, label="streak"),
        gr.Slider(10, 250, value=25, step=5, label="stillness frames"),
        gr.Slider(0.01, 0.30, value=0.10, step=0.01, label="motion threshold"),
    )


_EVENT_HEADERS = ["帧号", "时间(s)", "bbox conf", "ST-GCN", "fall_prob", "截图文件"]


_HELP_MD = """\
# 帮助 · falldown-cascade

## 一、部署

### 1.1 安装依赖

```bash
pip install falldown-cascade[ui]
# PoseC3D 时序分类器 (可选, 实测 FP 过滤率 59%)
pip install "mmaction2>=1.2,<2" mmcv-lite importlib_metadata
```

### 1.2 模型权重

源码仓库已在 `models/` 子目录提供运行所需权重。包安装/自定义部署时,
请提供同名权重目录, 也可设置 `FALLDOWN_CASCADE_MODEL_DIR` 或传绝对模型路径。

| 文件 | 用途 | 大小 | 来源 |
|---|---|---|---|
| `models/falldown.pt` | **跌倒专用 bbox 检测器** (自训练) | 44 MB | 源码仓库已附带 |
| `models/yolo11n.pt` | 人体门控 | 5 MB | 源码仓库已附带 |
| `models/yolo26n-pose.pt` | 关键点提取 (PoseC3D 用) | 7.5 MB | 源码仓库已附带 |
| `models/posec3d_ntu60_xsub_kpt.pth` | 时序动作分类 | 8 MB | 源码仓库已附带 |

### 1.3 启动方式

```bash
# 一键启动 (自动确保/下载 go2rtc; 先结束占端口的旧实例再起新的)
./run.sh                                        # Linux / macOS
run.bat                                         # Windows

# 或手动起 Gradio Web UI
python -m falldown_cascade.ui                   # http://localhost:7860

# CLI 本地视频
falldown-cli detect input.mp4 -o annotated.mp4

# CLI 实时流
falldown-cli stream --source rtsp://user:pwd@ip:554/path
falldown-cli stream --source 0                  # 本机摄像头
```

---

## 二、检测 Tab (单次检测)

适合上传一段视频 / 一张图片 / 测一路 RTSP 看效果, 不长时间运行。

**统一输入路由**: 一个输入框, 系统自动判断类型:
- 拖拽 / 点击上传本地图片或视频文件
- Ctrl+V 粘贴剪贴板图片
- 输入文本, 自动识别:
  - 数字 `0` / `1` / ... → 本机摄像头
  - `rtsp://` / `rtmp://` → 网络实时流
  - `http://` / `https://` → yt-dlp 下载后处理
  - 本地文件路径 → 视频/图片 (按扩展名)

**参数 slider** (仅本次检测生效, 不影响多路监控):
- bbox conf · streak · stillness frames · motion threshold (含义见 [四、参数详解](#四参数详解))

**输出区三个子 tab** (点击切换):
- 📺 **实时**: 标注预览 (边框 + track id + ST-GCN 判定)
- 📷 **截图**: ALARM 触发时自动截图, 网格陈列, 点击放大
- 📷 **截图**: 截图廊, 点开放大
- ⏯ **回放**: 点截图廊里任一张 → 上方播放器自动播放它的 2s 片段 (前 1s + 后 1s)

---

## 三、多路监控 Tab (长时运行)

适合 7×24 接 N 路家用摄像头 / 监控位。和检测 tab **完全独立**, 一套全局检测参数, 各路独立线程, 模型单例共享。

### 3.1 顶部状态条 + 布局

- 顶部显示 **🟢 在线 / 🔴 离线** 计数, 添加 / 删除摄像头后自动更新
- 4 个布局按钮: **2×3** (6 路) · **3×4** (12 路) · **4×5** (20 路) · **1+5** (主+巡视)
- 流多于布局容量时自动出现 ◀ 上一页 / 下一页 ▶

### 3.2 ➕ 添加摄像头

**前置依赖**: go2rtc 必须可用 (见 3.2.1)。falldown 启动时会自动检测/启动 go2rtc, 失败的话 UI 上会显示明确错误。

点击右上角 "➕ 添加摄像头" 按钮展开表单:
- **名称**: 客厅 / 前台 / 后院 ... (中文 OK; 内部 sanitize 成字母数字下划线做 go2rtc 流名)
- **视频源 (用于检测)**:
  - RTSP: `rtsp://user:pwd@192.168.1.10:554/Streaming/Channels/101`
  - USB 摄像头索引: `0` / `1` / `2`
  - 本地视频文件 (循环回放, 演示用): `G:/path/to/test.mp4`
- **启用跌倒检测**: 关闭 → 只预览不推理 (节省 GPU)

确认后:
- **自动注册给 go2rtc** (REST API 写入)
- falldown 检测仍**直连原 RTSP** 跑 cascade
- 预览格子显示 go2rtc 的 WebRTC 流 (亚秒延迟, 浏览器原生解码)
- 写入 `~/.falldown_cascade/config.yaml` 的 `streams:` 段 (只存原 RTSP, 不存 go2rtc URL)

#### 3.2.1 go2rtc 集成 (强依赖)

**为什么必须有**: Gradio 的 `gr.Image` 轮询 JPEG, 预览本质就是卡顿的 PPT (默认 1fps), 跟生产监控不在一个量级。本项目**全权委托 go2rtc** 做 RTSP→WebRTC 转流, 浏览器直接看 WebRTC, 不经过 Python.

**两种部署模式 (自动检测)**: 启动时**探测 go2rtc 的 HTTP API (`:1984`)** —— 发 `GET /api/streams` 校验 JSON, 确认对端真是 go2rtc (而不是只看端口被占):

1. **共用模式**: API 有响应 → falldown 通过 REST API 把流加到现有 go2rtc 实例。**与你别的项目 (Frigate / 你那个 go2rtc) 零冲突**。
2. **自启模式**: API 无响应 + 端口空 + PATH 里有 `go2rtc` 二进制 → falldown 以**脱离 console 的后台进程**启动它; 关掉 UI 窗口不会把它带走 (留给下次复用), UI 正常退出时自动清理。

**配置项** (`~/.falldown_cascade/config.yaml` 的 `go2rtc:` 段, 都有默认值):
```yaml
go2rtc:
  host: 127.0.0.1
  api_port: 1984
  rtsp_port: 8554
  binary: go2rtc       # PATH 名 / 绝对路径
  auto_start: true     # false = 仅共用模式, 找不到就报错
```

**手动操作**:
- 添加摄像头 = 你这边 UI 点 ➕, 自动转成 go2rtc 的 `PUT /api/streams?name=<safe_name>&src=<rtsp_url>`
- 删除摄像头 = 自动转成 `DELETE /api/streams?src=<safe_name>`
- 流名 sanitize 规则: 中文 / 空格 / 特殊字符 → 下划线, 例: `客厅` → `客厅`(中文 unicode 是 word char)、 `Front Door` → `Front_Door`

**go2rtc 安装** (自启模式才需要; 共用模式无需安装):
- **自动 (推荐)**: `run.sh` / `run.bat` 会按 OS/架构自动下载到 `~/.falldown_cascade/bin/`; 也可单独跑 `python -m falldown_cascade.setup_go2rtc`
- **手动**: 从 [go2rtc releases](https://github.com/AlexxIT/go2rtc/releases) 下载放进 PATH (或在 yaml 配 `go2rtc.binary` 绝对路径)
- **Docker / NAS**: 用户自己起一份, falldown 自动走共用模式

**架构图**:
```
摄像头 (RTSP)
   │  (一份给 go2rtc, 一份给 falldown 检测)
   ├──→ go2rtc → WebRTC → 浏览器 <iframe>  (预览, 亚秒延迟)
   └──→ falldown _StreamGrabber → YOLO+PoseC3D → 告警 (检测, 不影响预览)
```

### 3.3 🗑 删除摄像头

每路图像下方有 "🗑 删除" 按钮, 点击立即停流 + 清子目录路径锁 + 从 yaml 移除。

### 3.4 ⚙️ 存储路径设置

告警截图 + 2s 短片的输出根目录, **默认在 C 盘** (`~/.cache/falldown_cascade/outputs/multistream`), 长时间运行会撑爆 C 盘。务必改到大容量盘:
- 输入新目录 (例如 `D:/falldown_outputs/`), 点应用
- 系统自动 `mkdir -p` + 写测试文件验证可写
- **已运行**的摄像头仍写原路径 (避免在线热迁移导致写入打架); **新增**摄像头从此用新路径; 重启 UI 后统一

存储结构: `<根>/<摄像头名>/<时间戳>_<帧号>.{png,mp4}`, 每路独立子目录。

### 3.5 🎯 检测参数 (多路全局)

| Slider | 默认 | 含义 |
|---|---|---|
| bbox 置信度 | 0.25 | 跌倒检测置信度阈值 |
| 连续命中帧数 | 5 | 连 N 帧命中才进静止判定 |
| 静止确认帧数 | 25 | 静止 N 帧才报警 (~1s @25fps) |
| 运动阈值 | 0.10 | bbox 中心位移 / 对角线 |
| **告警冷却 (秒)** | **10** | 同一人 N 秒内不重复报警 (按本路实际 fps 自动换算成帧数) |
| ☑️ PoseC3D | ON | 时序 FP 过滤 (FP 过滤率 59%) |

人体门控默认开启: 仅在 fall 候选接近报警时裁剪候选框, 用 `yolo11n.pt` 判断里面是否有人。
它不是每帧整图跑 person 检测, 对常态帧率影响很小。

改完点应用 → 写回 yaml → 新摄像头立即生效, 已运行的需重启 UI 生效。

### 3.6 🔔 告警通知 (Webhook)

告警触发时, 每次告警起一个 daemon 线程, 把 JSON payload **POST** 到下游接收端 (如 Switchboard / Home Assistant / ntfy 自部署), 由接收端再 fan-out 给手机推送 / 短信 / 钉钉等。

**为什么走 HTTP, 而不是直接函数调用?**

抽象上 webhook 等价于"跨进程传参"——`notify(payload)` 函数调用是同进程的, HTTP `POST /api/alarm` 是跨进程的, 逻辑等价, 只是通道不同。本项目用 HTTP 因为:
- falldown-cascade 是 Python, 下游 (Switchboard) 通常是 Node.js — 不同 runtime 跨不了函数调用
- 检测和通知大概率在不同机器 (GPU 机做检测, NAS/Pi 做常驻通知) — HTTP 跨网络省事
- 一对多扇出: Switchboard 收到一条 → 转发给 N 台已订阅 PWA, 加 receiver 不用动 falldown 代码

**配置 (默认关闭, 避免新用户没填 URL 乱发)**:

- UI 启用并填 URL → 点应用 → 写回 `~/.falldown_cascade/config.yaml` 的 `webhook:` 段
- 改完**新增**摄像头立即用新 webhook;**已运行**的需重启 UI 才生效
- 异步发送, 不阻塞推理流水线;HTTP 失败只写终端 log, 不影响告警截图录制

**Payload schema** (JSON, application/json):
```json
{
  "event": "fall_alarm",
  "timestamp": 12.345,               // 视频时间 (秒)
  "frame_idx": 308,
  "track_id": 17,
  "bbox": [120.0, 340.0, 380.0, 720.0],
  "bbox_confidence": 0.87,
  "stgcn_action": "Fall Down",       // PoseC3D top-1, 可能为 null
  "stgcn_fall_prob": 0.92,
  "source": "falldown-cascade/0.x.x"
}
```

**HMAC 鉴权 — 何时需要**:

只防一件事: **别人也能 POST 假告警刷你手机**。是否需要看部署位置:

| 场景 | 是否需要 HMAC | 原因 |
|---|---|---|
| falldown 和接收端**同机** + localhost | ❌ 不要 | 外人到不了 |
| 同一 **Tailscale / WireGuard** 子网 | ❌ 不要 | 隧道已经认证过身份 |
| 同**局域网** (有客人 Wi-Fi / 弱网络) | 可选 | 看你信不信 LAN |
| **公网**暴露 (NAS DDNS / 反向代理) | ✅ **必须** | 任何 curl 都能调 |

**家用场景留空即可**, 上面 UI "HMAC 共享密钥" 框留空 → 发送不签名 → 接收端别配 `alarmSecret` 就直接放行。

**HMAC 启用时**:
- UI 填"HMAC 共享密钥"(跟接收端 alarmSecret 一致)
- 发送时请求头自动加: `X-Falldown-Signature: sha256=<hex>`
- 签名内容 = 完整 request body bytes (接收端必须用 raw body 验, 不是 re-parse 后的 object)

**测试联调**: 点 🚀 测试发送 → 用假事件 (track_id=-1) POST 一次, 验证接收端能收到。事件字段 track_id=-1 用来跟真告警区分。

**接收端对接**: 实现 `POST /api/alarm`, 读取上方 JSON payload, 可再转发 Web Push / 短信 / IM 机器人等。

### 3.7 📋 每路状态明细

折叠面板, 显示每路 frames 处理数 / 告警次数 / 故障信息。点 🔄 刷新状态 实时拉一次 (不开自动轮询避免占用浏览器 JS 线程)。

---

## 四、参数详解

融合决策流程 (ready 时即 streak ≥ 5 且 stillness ≥ N 且 cooldown ok):
```
1. 无 ST-GCN / 无投票   → 保留 (信 bbox)
2. ST-GCN 硬覆盖         → 降级 (压倒 kin)
    - top-1 非 Fall Down 且 conf ≥ stgcn_kin_override_min_conf  (默认 0.6)
    - 或 fall_prob < stgcn_fall_prob_veto_floor  (默认 0.005)
3. kin spike             → 保留 (TP 兜底信号)
4. ST-GCN 中等非 Fall    → 降级
    - top-1 非 Fall Down 且 conf ≥ stgcn_downgrade_min_conf  (默认 0.3)
5. 人体门控无 person      → 压制 (过滤非人目标误报)
6. 否则                  → 保留
```

### bbox 触发层

| 参数 | 默认 | 含义 |
|---|---|---|
| `bbox_conf` | 0.25 | 跌倒检测器置信度;调高漏检, 调低 FP 爆炸 |
| `bbox_streak` | 5 | 连续命中 N 帧才进静止判定;防闪烁 |
| `alarm_cooldown_seconds` | 10.0 | 同一 track 告警冷却 (秒), 按本路实际 fps 换算成帧 |

### 静止确认层

| 参数 | 默认 | 含义 |
|---|---|---|
| `stillness_frames` | 25 | 静止 N 帧才报警 (~1s @25fps);调高延迟响应 |
| `motion_threshold` | 0.10 | 中心位移 / 对角线 > 此值 = 显著运动;调低则呼吸就触发 |

### 运动学 (TP 兜底, 不在 UI 暴露)

| 参数 | 默认 | 含义 |
|---|---|---|
| `kin_vy_max_spike` | 0.10 | 单帧 bbox 底部下移 / bbox 高度; 超过视为"冲击" |
| `kin_ar_flip` | 0.50 | 长宽比 h/w 从起点最大下降量; 超过视为"站→躺翻转" |

### PoseC3D 时序过滤层

| 参数 | 默认 | 含义 |
|---|---|---|
| 时序分类器 | PoseC3D NTU60 60 类 | 2026-05-12 起 tsstg 已下线 |
| `stgcn_downgrade_min_conf` | 0.3 | 中等降级门槛 |
| `stgcn_fall_prob_veto_floor` | 0.005 | Fall Down 绝对概率低于此值强制降级 |
| `stgcn_kin_override_min_conf` | 0.6 | 压倒 kin 需要的 PoseC3D 置信度 |

### 人体门控

| 参数 | 默认 | 含义 |
|---|---|---|
| `enable_person_gate` | true | fall 候选裁片中必须检测到 person 才允许报警 |
| `person_model` | yolo11n.pt | COCO person 检测器;源码仓库已在 `models/` 提供 |
| `person_gate_conf` | 0.20 | 裁片内 person 阈值 |

### 隐藏 yaml 字段 (UI 不暴露, 高级用户手编)

| 字段 | 默认 | 用途 |
|---|---|---|
| `performance.infer_every_n_frames` | 1 | 抽帧推理步长。1=每帧, 6=每 6 帧推一次。家用一般不动 |
| `performance.falldown_class_id` | 0 | falldown.pt 的跌倒类别 ID |

---

## 五、实测基准 (20 视频, 2026-04-22)

| 配置 | TP 保留 | FP 过滤 | Precision |
|---|---|---|---|
| bbox-only (无时序) | — | — | 37% |
| **bbox + PoseC3D + veto** (当前默认) | **100%** | **59%** | **59%** |
| ~~bbox + tsstg~~ (已下线) | 100% | 6% | 38% |

---

## 六、故障排查

### RTSP 连不上 / 卡顿
- 默认走 **UDP** (LAN 上低延迟, 摄像头友好)。单次丢包不会杀连接 (容忍 30 帧 ≈ 1s)
- 确认网络: `ping 摄像头IP`
- 确认凭据: `ffplay rtsp://user:pwd@ip:554/...` 能否播
- **公网 / 不可信网络 / Wi-Fi 干扰严重场景**改 TCP: 启动前设环境变量
  ```bash
  # Linux / macOS
  export OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|stimeout;5000000"
  # Windows PowerShell
  $env:OPENCV_FFMPEG_CAPTURE_OPTIONS = "rtsp_transport;tcp|stimeout;5000000"
  ```
  再 `python -m falldown_cascade.ui` 启动

### 添加摄像头失败
- "无法打开视频源": URL / 索引拼错 — 用 `ffplay <source>` 单独验
- "视频源未返回有效分辨率": 摄像头吐流没准备好 — 等一下重试
- "<name> 已存在": 改个名字 (中文 OK)

### ALARM 过于敏感 (正常坐下被误判)
- 提高 **静止确认帧数** (如 50 → 要求静止更久)
- 关闭再开 **PoseC3D** 确认 ST-GCN 在帮你过滤而不是 noisy

### ALARM 漏检 (真跌倒没响)
- 降低 **bbox 置信度** (如 0.15) — 注意 FP 会增
- 检查 PoseC3D 是否误把跌倒判成别的动作: 看截图廊 caption 或下方明细表的 ST-GCN 列
- **不要** 换 yolov8x / yolo11 等通用模型: 本仓库的 `falldown.pt` 是跌倒数据集 fine-tune 过的, 通用 YOLO 在"跌倒姿态"上召回率远低于它

### 改了存储路径, 旧告警怎么办
- UI 不主动迁移, 也不删旧文件 (避免误删)
- 旧目录默认: `C:/Users/<你>/.cache/falldown_cascade/outputs/multistream/`
- 手动用资源管理器搬到新目录即可, 子目录结构兼容

### Webhook 测试发送成功但接收端没收到
- 推荐接收端: [newtv-ai/switchboard](https://github.com/newtv-ai/switchboard), 可把 webhook 告警转发到手机 / PWA
- 用 `curl -X POST <你的 URL>` 直接打一下, 看接收端是不是真的开着 / 端口对不对
- 启用 HMAC 时确认两端 secret 完全一致;接收端必须验 **raw body bytes** (不是 re-parsed 后的 JSON)
- 看 UI 启动终端: WebhookNotifier 失败会写 log (不在浏览器);常见 SSL 证书错 / 连接被拒

### "提示 PoseC3D 不可用"
- `pip install "mmaction2>=1.2,<2" mmcv-lite importlib_metadata`
- 权重文件确认在 `models/posec3d_ntu60_xsub_kpt.pth`
- `posec3d.py` 会自动处理 mmaction2 1.2 的几个已知兼容问题;若仍失败,请带完整 traceback 提 issue
"""


def _build_output_panel():
    """统一右侧输出面板。3 子 tab: 实时 / 截图 / 回放, 下方状态+明细。

    - 📷 截图: 截图廊 (点开可放大)。
    - ⏯ 回放: 下方可点击截图廊 + 上方 2s 播放器 (默认隐藏, 点某张截图才出现并播放它的
      2s 片段; 取代原「选择 ALARM」下拉)。
    返回 8 元: (img_live, gallery_shot, gallery_play, video, clip_paths_state,
                status, table, webrtc_live)"""
    with gr.Tabs():
        with gr.Tab("📺 实时"):
            # RTSP: go2rtc WebRTC 预览 (浏览器原生解码, 服务端零推帧开销); 默认隐藏, RTSP 时显示
            webrtc_live = gr.HTML(visible=False)
            img_live = gr.Image(
                label="实时", height=480, interactive=False, streaming=True, show_label=False
            )
        with gr.Tab("📷 截图"):
            gallery_shot = gr.Gallery(
                label="ALARM 截图",
                columns=3,
                height=300,
                object_fit="contain",  # 不裁图; 单元 16:9 由 .shot-gallery CSS 控制 (见 _APP_CSS)
                show_label=False,
                allow_preview=True,  # 点开放大看
                elem_classes=["shot-gallery"],
            )
        with gr.Tab("⏯ 回放 (点截图播放)"):
            # 播放器默认隐藏, 点下方某张截图后才出现并播放, 别空占一大块
            video = gr.Video(
                label="2s 回放", height=360, autoplay=True, show_label=False, visible=False
            )
            gallery_play = gr.Gallery(
                label="点一张截图 → 上方播放它的 2s 片段",
                columns=3,
                height=300,
                object_fit="contain",
                show_label=True,
                allow_preview=False,  # 点击=选中播放, 不弹放大遮罩 (避免和 .select 冲突)
                elem_classes=["shot-gallery"],
            )
            clip_paths_state = gr.State([])  # 与截图廊同序的 2s mp4 路径, 点图时按 index 取
    status = gr.Markdown("**状态**：等待")
    table = gr.HTML()  # 明细表自渲染 HTML, 见 _clips_to_table_html (gr.Dataframe 流式下不长行)

    # 点回放廊里某张截图 → 按 index 取该 clip 的 2s mp4, 显示播放器并播 (取代原下拉)
    def _on_play_select(clip_paths, evt: gr.SelectData):
        if clip_paths and evt.index is not None and 0 <= evt.index < len(clip_paths):
            p = clip_paths[evt.index]
            if p:
                return gr.update(value=p, visible=True)
        return gr.update()  # mp4 还没落盘 / 越界: 保持当前视频不动

    gallery_play.select(_on_play_select, [clip_paths_state], [video])
    return (img_live, gallery_shot, gallery_play, video, clip_paths_state,
            status, table, webrtc_live)


# ──────────────────────────────────────────────────────────────────────
#  多路监控 Tab
# ──────────────────────────────────────────────────────────────────────

_STREAM_MANAGER: StreamManager | None = None
_STREAM_MANAGER_LOCK = threading.Lock()
# launch() 设置；让 _get_stream_manager / _build_multistream_tab 拿到 CLI --config 路径
_ACTIVE_CONFIG_PATH: Path | None = None

_GO2RTC: Go2rtcManager | None = None
_GO2RTC_LOCK = threading.Lock()
_GO2RTC_INIT_ERROR: str | None = None  # 启动失败时给 UI 显示


def _get_go2rtc(retry: bool = False) -> Go2rtcManager | None:
    """全局 go2rtc 管理器。第一次访问时 ensure_running。

    失败 → 把错误写到 _GO2RTC_INIT_ERROR 给 UI 显示, 返回 None。
    设计成 UI 仍能起来 (用户能看到错误并修配置), 不让 ImportError 把 UI 锁死。

    retry=True (用户点"添加摄像头"时): 清掉上次失败的错误重新尝试一次, 修好
    go2rtc 后不必重启整个 UI。预览刷新等热路径用 retry=False, 走缓存的错误,
    不会每秒重复 spawn go2rtc。
    """
    global _GO2RTC, _GO2RTC_INIT_ERROR
    if _GO2RTC is not None:
        return _GO2RTC
    if _GO2RTC_INIT_ERROR is not None and not retry:
        return None
    with _GO2RTC_LOCK:
        if _GO2RTC is not None:
            return _GO2RTC
        if _GO2RTC_INIT_ERROR is not None and not retry:
            return None
        _GO2RTC_INIT_ERROR = None  # 重试: 先清旧错误再尝试
        cfg = load_config(_ACTIVE_CONFIG_PATH)
        gc = cfg.go2rtc
        mgr = Go2rtcManager(
            binary=gc.binary,
            host=gc.host,
            api_port=gc.api_port,
            rtsp_port=gc.rtsp_port,
        )
        # auto_start=False 时, 只允许共用 (探测 HTTP API, 不在跑就报错)
        if not gc.auto_start and not mgr.client.ping():
            _GO2RTC_INIT_ERROR = (
                f"go2rtc 未运行 (auto_start=False)。请手动启动 go2rtc 监听 "
                f"{gc.host}:{gc.api_port} 后刷新页面。"
            )
            return None
        try:
            mgr.ensure_running()
            _GO2RTC = mgr
            return _GO2RTC
        except RuntimeError as e:
            _GO2RTC_INIT_ERROR = str(e)
            return None


def _build_notifier_from_config(wh: WebhookConfig) -> Notifier | None:
    """根据 yaml.webhook 段构造 Notifier 实例; 未启用/URL 空 → None。

    URL 不合法 (非 http(s)) 不抛, 打日志后返回 None — 避免一行错配把 UI 锁死。
    """
    if not wh.enabled or not wh.url.strip():
        return None
    try:
        return WebhookNotifier(
            url=wh.url.strip(),
            secret=(wh.secret.strip() or None),
            extra_fields={
                k: v
                for k, v in {
                    "elder_id": os.environ.get("FALLDOWN_ELDER_ID")
                    or os.environ.get("ELDER_ID")
                    or "",
                    "camera_id": os.environ.get("FALLDOWN_CAMERA_ID")
                    or os.environ.get("CAMERA_ID")
                    or "",
                }.items()
                if v
            }
            or None,
        )
    except ValueError as e:
        import logging
        logging.getLogger(__name__).warning("WebhookNotifier 构造失败, 告警将不发送: %s", e)
        return None


def _get_stream_manager() -> StreamManager:
    """全局单例。第一次访问时:
       (a) 加载所有流并启动
       (b) 把每路同步注册给 go2rtc (即使 go2rtc 不可用也不阻塞 mgr)
    """
    global _STREAM_MANAGER
    if _STREAM_MANAGER is None:
        with _STREAM_MANAGER_LOCK:
            if _STREAM_MANAGER is None:
                cfg = load_config(_ACTIVE_CONFIG_PATH)
                out_root = _resolve_multistream_output_dir(cfg.ui.output_dir)
                notifier = _build_notifier_from_config(cfg.webhook)
                mgr = StreamManager(out_root, cfg.performance, notifier=notifier)

                # 把 yaml 里的流同步注册给 go2rtc (重启或共用场景)
                go2rtc = _get_go2rtc()
                for s in cfg.streams:
                    mgr.add_stream(s)
                    if go2rtc is not None:
                        try:
                            go2rtc.client.add_stream(
                                sanitize_stream_name(s.name), str(s.source)
                            )
                        except Exception as e:
                            import logging
                            logging.getLogger(__name__).warning(
                                "go2rtc add_stream(%r) 失败 (启动同步), 预览可能不可用: %s",
                                s.name, e,
                            )
                mgr.start_all()
                _STREAM_MANAGER = mgr
    return _STREAM_MANAGER


def _current_multistream_output_dir() -> Path:
    """当前 StreamManager 实际使用的输出根目录;mgr 未初始化时回退到 cfg/默认。"""
    if _STREAM_MANAGER is not None:
        return _STREAM_MANAGER._root  # 已实例化用真值, 反映运行中状态
    cfg = load_config(_ACTIVE_CONFIG_PATH)
    return _resolve_multistream_output_dir(cfg.ui.output_dir)


def _multistream_status_brief() -> str:
    """顶部状态条 — 在线/离线 计数 + 总路数。"""
    mgr = _get_stream_manager()
    status = mgr.slot_status()
    if not status:
        return "### 📷 多路视频监控\n🟢 在线 **0**  🔴 离线 **0**"
    online = sum(1 for st in status.values() if st["started"] and not st["error"])
    offline = len(status) - online
    return (
        f"### 📷 多路视频监控\n"
        f"🟢 在线 **{online}**  🔴 离线 **{offline}**  · 共 {len(status)} 路"
    )


def _multistream_status_detail() -> str:
    """每路状态明细 (帧数 / 告警数 / 错误), 下方持续刷新。"""
    mgr = _get_stream_manager()
    status = mgr.slot_status()
    if not status:
        return ""
    lines = []
    for name, st in status.items():
        err = f" ❌ `{st['error']}`" if st["error"] else ""
        flag = "🟢" if st["started"] and not st["error"] else "🔴"
        lines.append(
            f"- {flag} **{name}** frames={st['frames_processed']} alarms={st['alarm_count']}{err}"
        )
    return "\n".join(lines)


# ─── 布局预设 ─────────────────────────────────────────────────────────────
# 每个 preset: (容量, 渲染函数)
# 渲染函数签名: (names: list[str], refresh_token: gr.State) -> None


def _persist_streams_after_change() -> str | None:
    """把当前 mgr 状态写回 YAML, 失败返回错误字符串, 成功返回 None。"""
    try:
        cfg = load_config(_ACTIVE_CONFIG_PATH)
        cfg.streams = _get_stream_manager().list_configs()
        save_config(cfg, _ACTIVE_CONFIG_PATH)
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def _parse_source(s: str):
    """'0' → 0 (USB 索引); 其他原样返回。"""
    s = s.strip().strip('"').strip("'")
    if s.isdigit():
        return int(s)
    return s


def _handle_add_camera(
    name: str,
    source: str,
    enable_detect: bool,
    refresh_token: int,
):
    """添加: 校验 → go2rtc 注册流 → mgr.add_stream → start → 持久化 → 触发 re-render。"""
    name = (name or "").strip()
    source_raw = (source or "").strip()

    def _err(msg: str):
        return (
            gr.update(visible=True, open=True),  # add_panel 保持打开
            name,
            source,
            gr.update(value=f"❌ {msg}", visible=True),
            refresh_token,
        )

    if not name:
        return _err("名称不能为空")
    if not source_raw:
        return _err("视频源不能为空")

    mgr = _get_stream_manager()
    if name in mgr.names():
        return _err(f'摄像头 "{name}" 已存在')
    # 不同显示名可能 sanitize 成同一个 go2rtc 流名 (如 "cam 1" / "cam_1"),
    # 否则第二个会覆盖第一个的 go2rtc 流并共用录制目录。按规范化后的名字判重。
    safe_name = sanitize_stream_name(name)
    for other in mgr.names():
        if sanitize_stream_name(other) == safe_name:
            return _err(f'名称 "{name}" 与已有 "{other}" 规范化后同名 ({safe_name}), 请换一个')

    # 先把流注册给 go2rtc (失败立即终止, 不污染 mgr 状态)。retry=True: 上次
    # go2rtc 启动失败的话, 这次用户主动添加时再试一次, 修好就不必重启 UI。
    go2rtc = _get_go2rtc(retry=True)
    if go2rtc is None:
        return _err(f"go2rtc 不可用: {_GO2RTC_INIT_ERROR or '未知错误'}")
    try:
        go2rtc.client.add_stream(safe_name, source_raw)
    except Exception as e:
        return _err(f"go2rtc 注册流失败: {type(e).__name__}: {e}")

    src = _parse_source(source_raw)
    cfg_stream = StreamConfig(
        name=name,
        source=src,
        enable_detection=enable_detect,
    )
    try:
        mgr.add_stream(cfg_stream)
        start_err = mgr.start_stream(name)
        if start_err:
            mgr.remove_stream(name)
            return _err(f"启动失败: {start_err}")
    except Exception as e:
        return _err(f"{type(e).__name__}: {e}")

    persist_err = _persist_streams_after_change()
    notice = (
        gr.update(value=f"⚠️ 已添加但未写入配置: {persist_err}", visible=True)
        if persist_err
        else gr.update(value="", visible=False)
    )
    # 成功 → 收起表单 + 清空输入 + 触发 re-render
    return (
        gr.update(visible=False, open=False),
        "",
        "",
        notice,
        refresh_token + 1,
    )


def _handle_apply_output_dir(new_path: str):
    """保存新输出根目录到 yaml。

    安全语义:
      - 仅写 yaml; 已运行流仍写旧路径, 新摄像头从此使用新路径
      - 重启 UI 后全部统一; 不在线热迁移避免文件锁/写入打架
      - 路径不存在 → 尝试 mkdir; mkdir 失败 → 报错不写 yaml
    返回: (current_path_md, notice_md)
    """
    new_path = (new_path or "").strip().strip('"').strip("'")
    if not new_path:
        return (
            f"**当前**: `{_current_multistream_output_dir()}`",
            gr.update(value="❌ 路径不能为空", visible=True),
        )
    try:
        target = Path(new_path).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        # 写测试文件检查可写
        probe = target / ".falldown_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except Exception as e:
        return (
            f"**当前**: `{_current_multistream_output_dir()}`",
            gr.update(value=f"❌ 路径不可用: {type(e).__name__}: {e}", visible=True),
        )

    try:
        cfg = load_config(_ACTIVE_CONFIG_PATH)
        cfg.ui.output_dir = str(target)
        save_config(cfg, _ACTIVE_CONFIG_PATH)
    except Exception as e:
        return (
            f"**当前**: `{_current_multistream_output_dir()}`",
            gr.update(value=f"❌ 写配置失败: {e}", visible=True),
        )

    note = (
        f"✅ 已保存到配置: `{target}`<br>"
        "<small>已运行的摄像头仍写入原路径, 重启 UI 后全部统一到新路径。</small>"
    )
    return (
        f"**当前**: `{_current_multistream_output_dir()}`",
        gr.update(value=note, visible=True),
    )


def _handle_apply_perf(
    bbox_conf: float,
    bbox_streak: int,
    stillness: int,
    motion: float,
    cooldown_seconds: float,
    enable_posec3d: bool,
):
    """保存检测参数到 yaml.performance。

    与 output_dir 同样的语义: 不热迁移正在跑的流, 新摄像头从此使用新参数。
    """
    try:
        cfg = load_config(_ACTIVE_CONFIG_PATH)
        cfg.performance.bbox_conf = float(bbox_conf)
        cfg.performance.bbox_streak = max(1, int(bbox_streak))
        cfg.performance.stillness_frames = max(1, int(stillness))
        cfg.performance.motion_threshold = float(motion)
        cfg.performance.alarm_cooldown_seconds = max(0.5, float(cooldown_seconds))
        cfg.performance.enable_posec3d = bool(enable_posec3d)
        save_config(cfg, _ACTIVE_CONFIG_PATH)
    except Exception as e:
        return gr.update(value=f"❌ 保存失败: {type(e).__name__}: {e}", visible=True)
    return gr.update(
        value="✅ 已保存。<small>新增摄像头立即使用新参数;已运行摄像头需重启 UI 后生效。</small>",
        visible=True,
    )


def _handle_apply_webhook(enabled: bool, url: str, secret: str):
    """保存 webhook 配置到 yaml.webhook;不在线热切换 (避免发到错地方)。"""
    url = (url or "").strip()
    secret = (secret or "").strip()
    if enabled:
        if not url:
            return gr.update(value="❌ 启用 Webhook 必须填 URL", visible=True)
        if not url.startswith(("http://", "https://")):
            return gr.update(value="❌ URL 必须是 http:// 或 https://", visible=True)
    try:
        cfg = load_config(_ACTIVE_CONFIG_PATH)
        cfg.webhook.enabled = bool(enabled)
        cfg.webhook.url = url
        cfg.webhook.secret = secret
        save_config(cfg, _ACTIVE_CONFIG_PATH)
    except Exception as e:
        return gr.update(value=f"❌ 保存失败: {type(e).__name__}: {e}", visible=True)
    msg = (
        "✅ 已保存。<small><b>新增</b>摄像头立即用新 webhook;"
        "<b>已运行</b>摄像头需重启 UI 才生效 (避免发到错地方)。</small>"
        if enabled
        else "✅ 已禁用 Webhook。<small>已运行摄像头到下次告警仍会按旧配置触发, 重启 UI 后停。</small>"
    )
    return gr.update(value=msg, visible=True)


def _handle_test_webhook(url: str, secret: str):
    """用一个伪造 FallEvent 发到指定 URL, 验证联调."""
    url = (url or "").strip()
    secret = (secret or "").strip()
    if not url or not url.startswith(("http://", "https://")):
        return gr.update(value="❌ 请先填 http(s):// URL", visible=True)
    try:
        notifier = WebhookNotifier(url=url, secret=(secret or None))
    except ValueError as e:
        return gr.update(value=f"❌ {e}", visible=True)

    # 假事件 — 接收端字段全 optional, 拿这个 payload 验联通即可
    import types
    fake_event = types.SimpleNamespace(
        timestamp=0.0,
        frame_idx=0,
        track_id=-1,
        bbox=(0.0, 0.0, 100.0, 200.0),
        bbox_confidence=0.99,
        stgcn_action="Fall Down",
        stgcn_fall_prob=0.95,
    )
    try:
        notifier.notify(fake_event)
    except Exception as e:
        return gr.update(value=f"❌ 发送失败: {type(e).__name__}: {e}", visible=True)
    return gr.update(
        value=(
            f"✅ 已异步发送测试事件到 `{url}`。<small>检查接收端日志, "
            f"事件字段 track_id=-1 用于区分真告警。HTTP 失败会写在 UI 终端 (不在浏览器)。</small>"
        ),
        visible=True,
    )


def _handle_remove_camera(name: str, refresh_token: int):
    """删除: go2rtc 删流 + mgr.remove_stream → 持久化 → 触发 re-render。错误吞掉, UI 总是前进。"""
    safe_name = sanitize_stream_name(name)
    try:
        _get_stream_manager().remove_stream(name)
        _persist_streams_after_change()
    except Exception:
        pass
    go2rtc = _get_go2rtc()
    if go2rtc is not None:
        try:
            go2rtc.client.remove_stream(safe_name)
        except Exception:
            pass
    return refresh_token + 1


def _render_cell(name: str, height: int, refresh_token, status_brief_md):
    """单路监控单元: 预览强制走 go2rtc WebRTC iframe + 名称 + 删除按钮。

    预览 URL 自动算: <go2rtc base>/stream.html?src=<sanitize(name)>
    go2rtc 不可用时格子显示错误占位 (但不阻塞其他路 / 不影响检测)。
    """
    safe_name = sanitize_stream_name(name)
    go2rtc = _get_go2rtc()
    with gr.Column(min_width=200):
        if go2rtc is None:
            from html import escape as _esc
            err = _esc(_GO2RTC_INIT_ERROR or "未知错误", quote=True)
            gr.HTML(
                f"""<div style='height:{height}px; background:#fffbeb;
                     border:1px dashed #f59e0b; border-radius:6px;
                     padding:14px; color:#92400e; font-size:0.88em;
                     overflow:auto;'>
                  <div style='font-weight:600; margin-bottom:4px;'>
                    ⚠️ {_esc(name)} 预览不可用
                  </div>
                  <div>go2rtc 未就绪: {err}</div>
                </div>"""
            )
        else:
            from html import escape as _esc
            webrtc = go2rtc.client.stream_webrtc_url(safe_name)
            gr.HTML(
                f"""<div style='position:relative; width:100%; height:{height}px;
                     background:#000; border-radius:6px; overflow:hidden;'>
                  <iframe src='{_esc(webrtc, quote=True)}'
                    style='width:100%; height:100%; border:0;'
                    allow='autoplay; encrypted-media; fullscreen'
                    sandbox='allow-scripts allow-same-origin allow-presentation'
                  ></iframe>
                  <div style='position:absolute; top:6px; left:8px;
                       background:rgba(0,0,0,0.55); color:#fff; padding:2px 8px;
                       border-radius:4px; font-size:0.85em;'>
                    📡 {_esc(name)}
                  </div>
                </div>"""
            )
        del_btn = gr.Button("🗑 删除", size="sm", variant="secondary")
        del_btn.click(
            fn=lambda tok, _n=name: _handle_remove_camera(_n, tok),
            inputs=[refresh_token],
            outputs=[refresh_token],
        ).then(_multistream_status_brief, outputs=[status_brief_md])


def _render_grid_uniform(rows: int, cols: int):
    """工厂: 返回 (cap, render_fn) 给均匀网格用。"""
    cap = rows * cols

    def _render(names, refresh_token, status_brief_md):
        img_height = 200 if cap > 9 else (260 if cap > 4 else 340)
        for r in range(rows):
            with gr.Row():
                for c in range(cols):
                    idx = r * cols + c
                    if idx >= len(names):
                        with gr.Column(min_width=200):
                            gr.Markdown(
                                f"<div style='height:{img_height}px; "
                                "border:1px dashed #ccc; border-radius:6px; "
                                "display:flex; align-items:center; justify-content:center; "
                                "color:#bbb;'>(空)</div>"
                            )
                        continue
                    _render_cell(names[idx], img_height, refresh_token, status_brief_md)

    return cap, _render


def _render_grid_1plus5(names, refresh_token, status_brief_md):
    """1 大 (左) + 5 小 (右 2×3 栅格)。容量 6, 适合"主监控 + 巡视"场景。"""
    if not names:
        return
    with gr.Row(equal_height=True):
        with gr.Column(scale=3, min_width=400):
            _render_cell(names[0], 520, refresh_token, status_brief_md)
        with gr.Column(scale=2, min_width=300):
            # 5 小: 2 行 × 3 列 (右下角空)
            for r in range(2):
                with gr.Row():
                    for c in range(3):
                        idx = 1 + r * 3 + c  # 1..6
                        if idx > 5 or idx >= len(names):
                            with gr.Column(min_width=100):
                                gr.Markdown(
                                    "<div style='height:160px; border:1px dashed #ccc; "
                                    "border-radius:6px; display:flex; align-items:center; "
                                    "justify-content:center; color:#bbb;'>(空)</div>"
                                )
                            continue
                        _render_cell(names[idx], 160, refresh_token, status_brief_md)


_LAYOUT_PRESETS: dict[str, tuple[int, object]] = {
    "2×3": _render_grid_uniform(2, 3),
    "3×4": _render_grid_uniform(3, 4),
    "4×5": _render_grid_uniform(4, 5),
    "1+5": (6, _render_grid_1plus5),
}
_DEFAULT_LAYOUT = "2×3"


def _build_multistream_tab():
    """多路监控 Tab — 顶部状态/布局/添加按钮 + 动态网格 (gr.render)。

    状态:
      refresh_token: 流增删后 +1 触发 re-render
      layout_state:  当前布局 key ("2×3"/"3×4"/"4×5"/"1+5")
      page_state:    分页 (流数 > 容量 时启用)
    """
    refresh_token = gr.State(0)
    layout_state = gr.State(_DEFAULT_LAYOUT)
    page_state = gr.State(0)

    # ─── 顶部状态条 + 操作按钮 ─────────────────────────────────────
    with gr.Row(equal_height=True):
        with gr.Column(scale=2, min_width=240):
            status_brief_md = gr.Markdown(_multistream_status_brief())
        with gr.Column(scale=3, min_width=420):
            with gr.Row():
                btn_2x3 = gr.Button("2×3", size="sm", scale=1, min_width=60)
                btn_3x4 = gr.Button("3×4", size="sm", scale=1, min_width=60)
                btn_4x5 = gr.Button("4×5", size="sm", scale=1, min_width=60)
                btn_1p5 = gr.Button("1+5", size="sm", scale=1, min_width=60)
                btn_add = gr.Button(
                    "➕ 添加摄像头", variant="primary", size="sm", scale=2, min_width=140
                )

    # ─── 添加摄像头表单 (默认折叠 + 隐藏, 点击右上按钮展开) ─────────
    add_panel = gr.Accordion("➕ 添加摄像头", open=False, visible=False)
    with add_panel:
        with gr.Row():
            new_name = gr.Textbox(
                label="名称", placeholder="客厅 / 前台 / 后院", scale=1, max_lines=1
            )
            new_source = gr.Textbox(
                label="视频源 (用于检测)",
                placeholder="rtsp://user:pwd@ip:554/...   或   0 (USB 索引)   或   本地文件路径",
                scale=3,
                max_lines=1,
            )
            new_detect = gr.Checkbox(label="启用跌倒检测", value=True, scale=0)
        add_err_md = gr.Markdown(visible=False)
        with gr.Row():
            cancel_btn = gr.Button("取消", size="sm", scale=0, min_width=80)
            confirm_btn = gr.Button(
                "确认添加", variant="primary", size="sm", scale=0, min_width=120
            )
        gr.Markdown(
            "<small>**视频源**: RTSP/RTMP URL · USB 索引 (0/1/2…) · 本地视频文件路径。<br>"
            "添加时自动把这路注册给 go2rtc, 预览通过 go2rtc WebRTC 转流 (流畅)。"
            "检测仍直连原 RTSP。</small>"
        )

    # ─── 输出路径设置 (折叠) ─────────────────────────────────────
    with gr.Accordion("⚙️ 存储路径设置", open=False):
        current_dir_md = gr.Markdown(f"**当前**: `{_current_multistream_output_dir()}`")
        gr.Markdown(
            "<small>每路告警写入 `<根>/<摄像头名>/`, 仅存告警截图 + 前后各 1s 共 2s MP4。"
            "默认在 C 盘用户目录, 改到大容量盘 (如 `D:/falldown_outputs/`) 避免撑爆。</small>"
        )
        with gr.Row():
            output_dir_input = gr.Textbox(
                label="新输出根目录",
                placeholder="例如 D:/falldown_outputs/  或  G:/falldown_outputs/",
                max_lines=1,
                scale=4,
            )
            apply_dir_btn = gr.Button("应用", variant="primary", size="sm", scale=0, min_width=80)
        dir_notice_md = gr.Markdown(visible=False)
        apply_dir_btn.click(
            _handle_apply_output_dir,
            inputs=[output_dir_input],
            outputs=[current_dir_md, dir_notice_md],
        )

    # ─── 检测参数设置 (折叠) ─────────────────────────────────────
    _now_cfg = load_config(_ACTIVE_CONFIG_PATH)
    _perf = _now_cfg.performance
    with gr.Accordion("🎯 检测参数", open=False):
        gr.Markdown(
            "<small>调整跌倒检测算法灵敏度。改完点应用, "
            "<b>新增</b>摄像头立即生效;<b>已运行</b>的摄像头需重启 UI 后生效 "
            "(避免在线热迁移导致漏报)。</small>"
        )
        with gr.Row():
            perf_conf = gr.Slider(
                0.05, 0.9, value=_perf.bbox_conf, step=0.05,
                label="bbox 置信度 (调高漏检, 调低 FP 爆炸)",
            )
            perf_streak = gr.Slider(
                1, 30, value=_perf.bbox_streak, step=1,
                label="连续命中帧数 (防闪烁)",
            )
        with gr.Row():
            perf_still = gr.Slider(
                10, 250, value=_perf.stillness_frames, step=5,
                label="静止确认帧数 (~1s @25fps)",
            )
            perf_motion = gr.Slider(
                0.01, 0.30, value=_perf.motion_threshold, step=0.01,
                label="运动阈值 (低呼吸就触发)",
            )
        with gr.Row():
            perf_cooldown = gr.Slider(
                0.5, 60, value=_perf.alarm_cooldown_seconds, step=0.5,
                label="告警冷却 (秒) — 同一人 N 秒内不重复报警",
            )
            perf_posec3d = gr.Checkbox(
                value=_perf.enable_posec3d,
                label="启用 PoseC3D 时序过滤 (FP 过滤率 59%, 需 mmaction2)",
            )
        with gr.Row():
            apply_perf_btn = gr.Button("应用", variant="primary", size="sm", scale=0, min_width=80)
        perf_notice_md = gr.Markdown(visible=False)
        apply_perf_btn.click(
            _handle_apply_perf,
            inputs=[perf_conf, perf_streak, perf_still, perf_motion, perf_cooldown, perf_posec3d],
            outputs=[perf_notice_md],
        )

    # ─── 告警通知 Webhook (折叠, 默认关) ─────────────────────────
    _wh = _now_cfg.webhook
    with gr.Accordion("🔔 告警通知 (Webhook)", open=False):
        gr.Markdown(
            "<small>告警触发时, 把 JSON payload POST 到下游接收端 "
            "(如 Switchboard / Home Assistant / ntfy)。<b>默认关闭</b>, "
            "启用前请确认 URL 填对, 否则告警发不出去也不会有人提醒。"
            "改完点应用, 新摄像头立即用新 webhook;已运行的需重启 UI。</small>"
        )
        wh_enabled = gr.Checkbox(value=_wh.enabled, label="启用 Webhook 告警")
        wh_url = gr.Textbox(
            label="接收端 URL",
            value=_wh.url,
            placeholder="例: https://nas.tail-xxx.ts.net/api/alarm",
            max_lines=1,
        )
        wh_secret = gr.Textbox(
            label="HMAC 共享密钥 (可选, 留空则不签名)",
            value=_wh.secret,
            placeholder="跟接收端 alarmSecret 一致即可;留空 = 不签名",
            type="password",
            max_lines=1,
        )
        with gr.Row():
            apply_wh_btn = gr.Button("应用", variant="primary", size="sm", scale=0, min_width=80)
            test_wh_btn = gr.Button(
                "🚀 测试发送", variant="secondary", size="sm", scale=0, min_width=120
            )
        wh_notice_md = gr.Markdown(visible=False)
        apply_wh_btn.click(
            _handle_apply_webhook,
            inputs=[wh_enabled, wh_url, wh_secret],
            outputs=[wh_notice_md],
        )
        test_wh_btn.click(
            _handle_test_webhook,
            inputs=[wh_url, wh_secret],
            outputs=[wh_notice_md],
        )
        gr.Markdown(
            "<small><b>Payload 格式</b>: "
            "<code>{event,timestamp,frame_idx,track_id,bbox,bbox_confidence,"
            "stgcn_action,stgcn_fall_prob,source}</code><br>"
            "<b>HMAC 头</b>: <code>X-Falldown-Signature: sha256=&lt;hex&gt;</code> "
            "(签名内容 = 完整 request body bytes)<br>"
            "<b>异步发送</b>: 每次告警起新 daemon 线程 POST, 不阻塞推理流水线。"
            "</small>"
        )

    # ─── 主网格 / 空状态 (随 layout / token / page 变动重渲染) ──────
    @gr.render(inputs=[refresh_token, layout_state, page_state])
    def render_grid(_token, layout, page):
        mgr = _get_stream_manager()
        names = mgr.names()

        if not names:
            gr.Markdown(
                "<div style='text-align:center; padding:80px 20px;'>"
                "<div style='font-size:3em; opacity:0.4;'>📷</div>"
                "<div style='font-size:1.2em; margin-top:0.6em; color:#666;'>"
                "暂无摄像头</div>"
                "<div style='font-size:0.95em; margin-top:0.4em; color:#999;'>"
                '请点击右上角 <strong style="color:#1976d2;">"➕ 添加摄像头"</strong> 添加'
                "</div></div>"
            )
            return

        preset = _LAYOUT_PRESETS.get(layout) or _LAYOUT_PRESETS[_DEFAULT_LAYOUT]
        cap, render_fn = preset
        total_pages = max(1, (len(names) + cap - 1) // cap)
        page = max(0, min(page, total_pages - 1))
        sliced = names[page * cap : (page + 1) * cap]

        if total_pages > 1:
            with gr.Row():
                prev_btn = gr.Button("◀ 上一页", size="sm", scale=0, min_width=80)
                gr.Markdown(
                    f"<div style='text-align:center;'>页 **{page + 1} / {total_pages}** · "
                    f"共 {len(names)} 路 (本页 {len(sliced)})</div>"
                )
                next_btn = gr.Button("下一页 ▶", size="sm", scale=0, min_width=80)
                prev_btn.click(lambda p: max(0, p - 1), inputs=[page_state], outputs=[page_state])
                next_btn.click(
                    lambda p, tp=total_pages: min(tp - 1, p + 1),
                    inputs=[page_state],
                    outputs=[page_state],
                )

        render_fn(sliced, refresh_token, status_brief_md)

    # 底部明细状态 (展开时再读, 不开自动 timer 避免 JS 反复 poll)
    with gr.Accordion("📋 每路状态明细", open=False):
        status_detail_md = gr.Markdown(_multistream_status_detail())
        refresh_status_btn = gr.Button("🔄 刷新状态", size="sm")
        refresh_status_btn.click(
            _multistream_status_detail, outputs=[status_detail_md]
        ).then(
            _multistream_status_brief, outputs=[status_brief_md]
        )
        gr.Markdown(
            f"<small>当前输出根目录: `{_current_multistream_output_dir()}`<br>"
            "(每路写入 `<根>/<摄像头名>/` 子目录, 仅存告警时刻截图 + 前后各 1s 共 2s 短片)</small>"
        )

    # ─── 事件绑定 ─────────────────────────────────────────────────
    btn_add.click(
        lambda: (
            gr.update(visible=True, open=True),
            gr.update(value="", visible=False),
        ),
        outputs=[add_panel, add_err_md],
    )
    cancel_btn.click(
        lambda: (gr.update(visible=False, open=False), "", "", gr.update(visible=False)),
        outputs=[add_panel, new_name, new_source, add_err_md],
    )
    confirm_btn.click(
        _handle_add_camera,
        inputs=[new_name, new_source, new_detect, refresh_token],
        outputs=[add_panel, new_name, new_source, add_err_md, refresh_token],
    ).then(_multistream_status_brief, outputs=[status_brief_md])

    # 布局按钮: 切布局时重置到第 0 页, 避免越界空页
    for btn, key in [(btn_2x3, "2×3"), (btn_3x4, "3×4"), (btn_4x5, "4×5"), (btn_1p5, "1+5")]:
        btn.click(
            lambda _k=key: (_k, 0),
            outputs=[layout_state, page_state],
        )


_APP_CSS = """
/* 隐藏 MultimodalTextbox 自带的 submit 箭头 — 用我们自己的 ▶ 检测 按钮 */
.hide-mm-submit button.submit-button,
.hide-mm-submit [data-testid="textbox-submit"],
.hide-mm-submit button[aria-label*="Submit"],
.hide-mm-submit button[aria-label*="Send"],
.hide-mm-submit button[aria-label*="发送"] {
    display: none !important;
}

/* ALARM 截图廊: 缩略图单元强制 16:9。gradio 默认 .thumbnail-item 是 ratio-square(1:1)
   方格, 16:9 截图 contain 进去上下大片留白。覆盖成 16:9 → 单元贴合截图, 不裁不留白。 */
.shot-gallery .thumbnail-item {
    aspect-ratio: 16 / 9 !important;
}
"""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="falldown-cascade") as demo:
        gr.HTML(
            '<div style="display:flex; align-items:baseline; gap:1.2em; flex-wrap:wrap;">'
            '<h1 style="margin:0; white-space:nowrap;">🚶‍♂️ falldown-cascade · 跌倒检测</h1>'
            '<span style="opacity:0.72; flex:1; min-width:300px;">'
            "bbox-first cascade: YOLO 跌倒检测 → IoU 跨帧链 → 静止确认 → "
            "人体门控 → ALARM → PoseC3D/ST-GCN 过滤 FP。"
            "每次 ALARM 自动截图 + 保存前后各 1s 共 2s 片段。"
            "</span></div>"
        )

        with gr.Tabs():
            # Tab 1: 检测 (图片 / 视频 / 路径 / URL / RTSP / 摄像头 统一入口, 后端自动路由)
            with gr.Tab("🎯 检测"):
                with gr.Row():
                    with gr.Column(scale=1):
                        u_input = gr.MultimodalTextbox(
                            label="📥 拖拽 / 粘贴 / 上传图片或视频, 或输入路径/URL/RTSP/摄像头索引",
                            placeholder=(
                                "拖拽图片/视频文件, Ctrl+V 粘贴剪贴板图片, 或在此输入:\n"
                                "  本地路径: G:/path/to/video.mp4\n"
                                "  YouTube/Bilibili: https://...\n"
                                "  RTSP: rtsp://[user]:[pwd]@[ip]:554/...\n"
                                "  摄像头: 0"
                            ),
                            file_types=["image", "video"],
                            file_count="single",
                            lines=3,
                            interactive=True,
                            elem_classes="hide-mm-submit",
                        )
                        u_conf, u_streak, u_still, u_motion = _make_param_sliders()
                        with gr.Row():
                            u_btn = gr.Button("▶ 检测", variant="primary", scale=3)
                            u_stop = gr.Button("⏹ 停止", scale=1)
                        gr.Markdown(
                            "**自动路由**: 文件 > 文本; 按扩展名/协议判图片 vs 视频。\n"
                            "- 图片 (扩展名 .jpg/.png/...) → 单帧 bbox 检测 (无时序)\n"
                            "- 视频文件 → cascade + PoseC3D 时序过滤\n"
                            "- RTSP / rtmp / 摄像头索引 → 实时流 (1-2s 延迟 + 断流重连)\n"
                            "- http(s) → yt-dlp 下载后处理\n\n" + _PARAM_DESC
                        )
                    with gr.Column(scale=2):
                        (u_img_out, u_gallery_shot, u_gallery_play, u_video_play, u_state,
                         u_status, u_table, u_webrtc) = _build_output_panel()
                # RTSP 输入: 先注册 go2rtc + 显示 WebRTC iframe (隐藏 gr.Image);
                # 检测本身走 headless, 服务端不推帧, CPU 全给检测线程。
                u_btn.click(_set_webrtc_preview, [u_input], [u_webrtc, u_img_out])
                u_event = u_btn.click(
                    detect_unified,
                    [u_input, u_conf, u_streak, u_still, u_motion],
                    [u_img_out, u_status, u_table, u_gallery_shot, u_gallery_play, u_state],
                )
                u_stop.click(
                    _stop_webrtc_preview, None, [u_webrtc, u_img_out], cancels=[u_event]
                )
                # 4 个参数滑块实时调参: 拖动松手即作用到正在跑的检测 (无需停掉重开)。
                # queue=False 是关键: 检测是无限运行的生成器, 占满 gradio 队列(默认并发=1);
                # 不加 queue=False 的话滑块事件会被排在检测后面、永远轮不到 → 阈值改不动 (调了不生效)。
                # queue=False 让它绕过队列、立刻执行 (已实测: 生成器跑着时 queue=False 事件
                # 即时执行, 下一帧即生效), 见 _live_param_setter。
                # 用 .change 而非 .release: .change 覆盖所有交互(拖动每一步/点轨道/键盘), 且默认
                # trigger_mode="always_last" 保证用户最终停的值一定被应用; .release 只在某些
                # 拖放结束时触发, 点轨道/键盘可能不发 → "调了不生效"。每次只是个轻量 setattr,
                # 拖动时多发几次无害(末值生效), 还顺带让状态栏 conf 跟着拖动实时刷新、便于验证。
                u_conf.change(_live_param_setter("_bbox_conf", float), [u_conf], None, queue=False)
                u_streak.change(_live_param_setter("_bbox_streak", int), [u_streak], None, queue=False)
                u_still.change(
                    _live_param_setter("_stillness_frames", int), [u_still], None, queue=False
                )
                u_motion.change(
                    _live_param_setter("_motion_threshold", float), [u_motion], None, queue=False
                )

            # Tab 3: 多路监控
            with gr.Tab("📺 多路监控"):
                _build_multistream_tab()

            # Tab 4: 帮助
            with gr.Tab("❓ 帮助"):
                gr.Markdown(_HELP_MD)

    return demo


def launch(
    server_name: str | None = None,
    server_port: int | None = None,
    share: bool = False,
    config_path: Path | None = None,
):
    """启动 Gradio UI。

    优先级：显式参数 > 配置文件 (~/.falldown_cascade/config.yaml) > 内置默认 127.0.0.1:7860
    要暴露给 Tailscale / 局域网，传 server_name="0.0.0.0" 或在配置文件 ui.host 改。
    """
    global _ACTIVE_CONFIG_PATH
    _ACTIVE_CONFIG_PATH = config_path
    # 注：load_config 已在模块顶部 import
    cfg = load_config(config_path)
    host = server_name if server_name is not None else cfg.ui.host
    port = server_port if server_port is not None else cfg.ui.port
    demo = build_app()
    demo.queue().launch(
        server_name=host,
        server_port=port,
        share=share,
        inbrowser=True,  # 启动后自动用默认浏览器打开（跨平台，gradio 底层走 webbrowser）
        allowed_paths=[str(_OUTPUT_DIR), str(Path(tempfile.gettempdir()))],
        css=_APP_CSS,
    )


if __name__ == "__main__":
    launch()
