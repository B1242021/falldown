"""
UI 运行时：
  - _FrameGrabber / _StreamGrabber: 后台线程拉流, 只保留最新帧 (RTSP 生产模式)
  - _FileGrabber: 顺序读视频文件, 接口对齐 stream
  - _Processor: 后台线程跑 cascade + 标注, 和 yield 解耦
  - _AlarmRecorder: 每次 ALARM 自动截图 + 保存前后各 1s 共 2s 视频
  - run_source: 统一入口, 三个 tab (文件上传 / 本地路径 / RTSP) 共用

设计原则 (生产级流):
  1. RTSP 解码线程独立, 只保留最新帧 (丢中间帧, 不累积延迟)
  2. Cascade 推理在 processor 线程, 不阻塞 UI yield
  3. Gradio 只负责推最新已标注帧, 浏览器自己决定渲染节流
  4. 每帧入 rolling buffer 供 ALARM 事件回溯保存
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from queue import Queue, Empty, Full

import cv2
import numpy as np

from falldown_cascade.cascade import FallEvent

logger = logging.getLogger(__name__)


# RTSP 默认: UDP 传输 (LAN 上低延迟 + 摄像头友好), ffmpeg 其他选项走默认.
#
# 之前的坑及修复:
#   - 旧默认带 fflags=nobuffer + flags=low_delay, 这是直播 / 视频会议场景用的,
#     ffmpeg 不缓冲任何东西, 单个 UDP 包丢了或乱序就让 cv2.read() 返回 False.
#     监控场景 (允许 ~500ms 延迟) 不需要这种激进设置, 已去掉
#   - 单次 read 失败在 _StreamGrabber._loop 也容忍了 (read_fail_tolerance=30),
#     不会因瞬时丢包就 release+reopen 杀掉好端端的 session
#   - 公网 / 不可信网络场景, 用户可外部覆盖为 TCP:
#       export OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|stimeout;5000000"
#
# setdefault: 用户可在外部覆盖.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;udp",
)


def _pick_backend(src) -> int:
    """Auto-pick cv2 backend by source type and platform.

    - str URL (rtsp:// / http(s)://) -> CAP_FFMPEG  (Linux default V4L2 cannot open RTSP)
    - int / "/dev/videoN" (USB)      -> CAP_DSHOW on Windows, CAP_V4L2 on Linux, ANY else
    - everything else                -> CAP_ANY (OpenCV auto-detect, e.g. local files)
    """
    if isinstance(src, str) and src.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return cv2.CAP_FFMPEG
    is_usb = isinstance(src, int) or (isinstance(src, str) and src.startswith("/dev/video"))
    if is_usb:
        if sys.platform == "win32":
            return cv2.CAP_DSHOW
        if sys.platform.startswith("linux"):
            return cv2.CAP_V4L2
    return cv2.CAP_ANY


# ─────────────────────────────────────────────────────
#  拉帧源 (统一接口: read_latest() → (idx, frame_bgr) | None)
# ─────────────────────────────────────────────────────


class _StreamGrabber:
    """RTSP / 摄像头后台线程拉流, 总是保留最新帧, 丢中间帧。"""

    def __init__(
        self,
        src,
        backend=None,
        max_reconnect: int | None = 3,
        soft_offline_after: int = 5,
        backoff_initial: float = 2.0,
        backoff_max: float = 60.0,
        read_fail_tolerance: int = 30,
    ):
        """
        Args:
            max_reconnect: 重连次数上限, None=无限重试 (多路监控 7×24 场景)
            soft_offline_after: 重连 N 次仍失败后, 在 self._err 写"重连中"
                让 UI 标记离线;在永久重试 (max_reconnect=None) 场景才有意义
            backoff_initial / backoff_max: 指数退避起步 / 上限 (秒)
            read_fail_tolerance: cv2.read() 连续失败 N 次后才视为真断线触发重连。
                单次 read 失败可能只是 UDP 丢包 / 解码器瞬时阻塞, 立刻 release
                会杀掉好端端的 session。30 ≈ 30 * 33ms = ~1s 数据丢失才重连
        """
        self._src = src
        self._backend = backend if backend is not None else _pick_backend(src)
        self._cap: cv2.VideoCapture | None = None
        self._latest: tuple[int, np.ndarray] | None = None
        self._frame_idx = 0
        self._stopped = False
        self._err: str | None = None
        self._max_reconnect = max_reconnect
        self._soft_offline_after = soft_offline_after
        self._backoff_initial = backoff_initial
        self._backoff_max = backoff_max
        self._read_fail_tolerance = read_fail_tolerance
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.fps = 25.0
        self.w = self.h = 0

    def start(self) -> bool:
        if not self._open():
            return False
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._thread.start()
        return True

    def _open(self) -> bool:
        cap = cv2.VideoCapture(self._src, self._backend)
        if not cap.isOpened():
            cap.release()  # 打开失败也要释放, 否则 VideoCapture 句柄泄漏
            self._cap = None
            self._err = f"无法打开 {self._src!r}"
            return False
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self._cap = cap
        return True

    def _loop(self):
        retries = 0
        backoff = self._backoff_initial
        bad_read_streak = 0  # 连续 cv2.read() 失败计数
        while not self._stopped:
            if self._cap is None or not self._cap.isOpened():
                # 硬上限场景 (检测 tab 默认 3 次) — 给完次数永久放弃
                if (
                    self._max_reconnect is not None
                    and retries >= self._max_reconnect
                ):
                    self._err = "流多次重连失败"
                    self._stopped = True
                    break
                retries += 1
                # 软离线: 永久重试场景下, 前几次静默 (瞬时抖动),
                # 之后才标 error 让 UI 显示离线状态
                if retries >= self._soft_offline_after:
                    self._err = (
                        f"流断开, 重连中 (第 {retries} 次, "
                        f"下次 {backoff:.0f}s 后)"
                    )
                time.sleep(backoff)
                backoff = min(backoff * 2, self._backoff_max)
                if self._stopped:  # backoff 期间被 stop() → 别再开新 capture (否则泄漏)
                    break
                self._open()
                continue
            ok, frame = self._cap.read()
            if not ok:
                # 关键修复: 单次 read 失败不立刻杀连接 (UDP 丢包 / 解码瞬时
                # 阻塞是常态, 直接 release 会摧毁本来好的 RTSP session)。
                # 累计到 N 次连续失败 (≈1s 无帧) 才视为真断线触发重连。
                bad_read_streak += 1
                if bad_read_streak < self._read_fail_tolerance:
                    time.sleep(0.03)  # 让出 CPU, 等下一帧
                    continue
                # 真断线 → 释放 + 反向走重连分支
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
                bad_read_streak = 0
                continue
            # 成功读到帧 → 清错 + 重置所有计数
            if retries > 0 or self._err is not None:
                self._err = None
                retries = 0
                backoff = self._backoff_initial
            bad_read_streak = 0
            with self._lock:
                self._frame_idx += 1
                self._latest = (self._frame_idx, frame)
        # 循环退出后 (stop() 置位 / 永久放弃) 在本线程内释放 capture。
        # open / read / release 全部只发生在本拉流线程, 杜绝 stop() 跨线程
        # release 与正在进行的 read() 相撞 (cv2.VideoCapture 非线程安全)。
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def read_latest(self):
        with self._lock:
            return self._latest

    def stop(self, join_timeout: float = 3.0):
        self._stopped = True
        # 不在此处 release: capture 由拉流线程退出时自行释放 (见 _loop 末尾)。
        # 这里只等线程收尾; 线程可能正阻塞在 read(), 给 join 一个上限不无限等。
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=join_timeout)

    @property
    def error(self):
        return self._err

    @property
    def is_stopped(self):
        return self._stopped


class _FileGrabber:
    """顺序读取视频文件, 接口对齐 _StreamGrabber。

    与 Stream 区别: 文件模式绝对不能丢帧。用有界阻塞队列让 decoder 等消费者
    (不然 decoder 秒级读完全部帧 → is_stopped=True → processor 立即 break,
    只处理了几帧)。is_stopped 也要等 queue 排空才算真停。
    """

    def __init__(self, path: str):
        self._path = path
        self._cap = cv2.VideoCapture(path)
        self._frame_idx = 0
        self._eof = not self._cap.isOpened()  # decoder 级 EOF
        self._err = None if self._cap.isOpened() else f"无法打开 {path!r}"
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        # 有界队列: 32 帧 (约 1s @ 30fps) 够 cascade 缓冲, 不会吃满内存
        self._queue: Queue = Queue(maxsize=32)
        self._stop_flag = False  # 主动 stop()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> bool:
        if self._eof:
            return False
        self._thread.start()
        return True

    def _loop(self):
        while not self._stop_flag:
            ok, frame = self._cap.read()
            if not ok:
                self._eof = True
                break
            self._frame_idx += 1
            # 阻塞 put: 消费者慢就等, 保证不丢帧
            while not self._stop_flag:
                try:
                    self._queue.put((self._frame_idx, frame), timeout=0.5)
                    break
                except Full:
                    continue
        # 循环退出后在本线程内释放 (同 _StreamGrabber: 避免 stop() 跨线程 release)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass

    def read_latest(self):
        """File 模式下实为 read_next_pending (顺序消费, 不丢帧)。"""
        try:
            return self._queue.get_nowait()
        except Empty:
            return None

    def stop(self, join_timeout: float = 3.0):
        self._stop_flag = True
        # capture 由解码线程退出时自行释放 (见 _loop 末尾), 这里只等线程收尾
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=join_timeout)

    @property
    def error(self):
        return self._err

    @property
    def is_stopped(self):
        """对消费者暴露的"停止"状态: 必须 decoder EOF 且队列已空"""
        return (self._eof or self._stop_flag) and self._queue.empty()


# ─────────────────────────────────────────────────────
#  告警录制器 (截图 + 前后各 1s 共 2s 视频)
# ─────────────────────────────────────────────────────


@dataclass
class AlarmClip:
    frame_idx: int
    timestamp: float  # 墙钟秒
    track_id: int
    bbox_confidence: float
    stgcn_action: str | None
    stgcn_fall_prob: float
    screenshot_path: Path
    clip_path: Path
    pending_post: int = 0  # 还需收多少后续帧才写入


class _AlarmRecorder:
    def __init__(
        self,
        output_dir: Path,
        fps: float,
        size: tuple[int, int],
        pre_seconds: float = 1.0,
        post_seconds: float = 1.0,
        prefix: str = "alarm",
    ):
        output_dir.mkdir(parents=True, exist_ok=True)
        self._dir = output_dir
        self._fps = fps
        self._w, self._h = size
        self._pre = max(1, int(pre_seconds * fps))
        self._post = max(1, int(post_seconds * fps))
        self._prefix = prefix
        # 滚动 pre 帧: 原始 BGR (无标注), 给 clip 用
        self._rolling_raw: deque[np.ndarray] = deque(maxlen=self._pre)
        # pending 剪辑: 每条收满 post 帧后落盘
        self._pending: list[tuple[list[np.ndarray], AlarmClip]] = []
        self._clips: list[AlarmClip] = []
        # recorder 被推理线程 (push_frame/on_alarm) 与 UI 读 (clips) / 停止线程
        # (finalize) 并发访问; 一把锁护住三个列表, 磁盘 I/O 放锁外做
        self._lock = threading.Lock()

    @property
    def clips(self) -> list[AlarmClip]:
        with self._lock:
            return list(self._clips)

    def push_frame(self, raw_bgr: np.ndarray) -> None:
        """每帧调 (传入原始未标注 BGR)。负责:
        - 追加到滚动 buffer 供下次 ALARM 回溯
        - 给所有 pending clip 追加后续帧, 收满就落盘 (落盘在锁外做)"""
        # 必须 copy: 入参可能是会被复写的 cv2 缓冲帧, 且本 buffer 要跨帧留存供告警回溯。
        # 拷一份快照, rolling 与各 pending clip 共享它 (只读), 拷贝放锁外缩短持锁。
        raw = raw_bgr.copy()
        finished = []
        with self._lock:
            self._rolling_raw.append(raw)
            still = []
            for buf, clip in self._pending:
                buf.append(raw)
                clip.pending_post -= 1
                if clip.pending_post <= 0:
                    finished.append((buf, clip))
                else:
                    still.append((buf, clip))
            self._pending = still
        for buf, clip in finished:
            self._write_clip(buf, clip)

    def on_alarm(self, ev: FallEvent, wallclock_ts: float) -> AlarmClip:
        """立刻保存截图 + 标记开始记录后续 post 帧。"""
        ts_tag = int(wallclock_ts * 1000)
        ss_path = self._dir / f"{self._prefix}_f{ev.frame_idx}_{ts_tag}.jpg"
        clip_path = self._dir / f"{self._prefix}_f{ev.frame_idx}_{ts_tag}.mp4"
        clip = AlarmClip(
            frame_idx=ev.frame_idx,
            timestamp=wallclock_ts,
            track_id=ev.track_id,
            bbox_confidence=ev.bbox_confidence,
            stgcn_action=ev.stgcn_action,
            stgcn_fall_prob=ev.stgcn_fall_prob,
            screenshot_path=ss_path,
            clip_path=clip_path,
            pending_post=self._post,
        )
        with self._lock:
            # pre 帧快照 + 截图帧引用都在锁内取, 磁盘写 (imwrite) 放锁外
            buf = [f.copy() for f in self._rolling_raw]
            screenshot = self._rolling_raw[-1] if self._rolling_raw else None
            self._pending.append((buf, clip))
            self._clips.append(clip)
        if screenshot is not None:
            cv2.imwrite(str(ss_path), screenshot)
        return clip

    def finalize(self) -> None:
        """流结束时, 把未收满 post 帧的 pending 也落盘 (用已有部分)。"""
        with self._lock:
            pending = self._pending
            self._pending = []
        for buf, clip in pending:
            self._write_clip(buf, clip)

    def _write_clip(self, buf: list[np.ndarray], clip: AlarmClip) -> None:
        if not buf:
            return
        # cv2 的 H.264 编码器(libopenh264) 在很多机器上是错误版本: avc1 写失败 / 静默回退 mpeg4,
        # 而浏览器 <video>/gradio 回放放不了 mpeg4 → 回放空白。所以优先用系统 ffmpeg(libx264)
        # 写真 H.264, 没 ffmpeg 才回退 cv2 mp4v(能写、能下载, 浏览器内放不了)。
        if self._write_clip_ffmpeg(buf, clip):
            return
        self._write_clip_cv2_mp4v(buf, clip)

    def _write_clip_ffmpeg(self, buf: list[np.ndarray], clip: AlarmClip) -> bool:
        """系统 ffmpeg(libx264) 把帧管道写成浏览器可放的 H.264/yuv420p。成功返回 True。"""
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            return False
        h, w = buf[0].shape[:2]
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(self._fps),
            "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(clip.clip_path),
        ]
        proc = None
        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            for f in buf:
                proc.stdin.write(f.tobytes())
            proc.stdin.close()
            proc.wait(timeout=30)
        except Exception:
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
            logger.exception("ffmpeg 写片段失败, 回退 cv2 mp4v")
            return False
        ok = (
            proc.returncode == 0
            and clip.clip_path.exists()
            and clip.clip_path.stat().st_size > 0
        )
        if not ok:
            try:
                clip.clip_path.unlink(missing_ok=True)  # 别留半截文件挡住回退
            except OSError:
                pass
        return ok

    def _write_clip_cv2_mp4v(self, buf: list[np.ndarray], clip: AlarmClip) -> None:
        """回退: cv2 mp4v(mpeg4)。能写、能下载, 但浏览器内放不了。"""
        h, w = buf[0].shape[:2]
        wr = cv2.VideoWriter(str(clip.clip_path), cv2.VideoWriter_fourcc(*"mp4v"), self._fps, (w, h))
        if not wr.isOpened():
            wr.release()
            logger.warning("VideoWriter 打不开, 跳过片段 %s", clip.clip_path)
            try:
                clip.clip_path.unlink(missing_ok=True)
            except OSError:
                pass
            return
        for f in buf:
            wr.write(f)
        wr.release()


# ─────────────────────────────────────────────────────
#  Cascade 后台处理器 (解耦 cascade 推理和 UI yield)
# ─────────────────────────────────────────────────────


def draw_events(frame, events, streak_threshold: int) -> None:
    """在 frame (BGR, 原地) 上画检测框 + 标签。

    既给 _Processor 标注用; 也给 UI 解耦显示用 —— 把 processor 的最新 events
    叠到 grabber 的原始帧上 (画面走源帧率, 框滞后 ~60ms, 肉眼无感)。
    """
    for ev in events:
        if ev.track_alarmed or ev.is_alarm:
            color = (0, 0, 255)
        elif ev.bbox_streak >= streak_threshold:
            color = (0, 165, 255)
        else:
            color = (0, 200, 0)
        x1, y1, x2, y2 = (int(v) for v in ev.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if ev.track_alarmed else 2)
        tag = f"id={ev.track_id} c={ev.bbox_confidence:.2f}"
        if ev.stgcn_action:
            tag += f" | {ev.stgcn_action} {ev.stgcn_confidence:.2f}"
        cv2.putText(
            frame,
            tag,
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


class _Processor:
    """后台线程: 从 grabber 取最新帧 → cascade.update_frame → 生成标注帧。
    UI yield 只从 self.latest_result 拉, 推理不会被 UI 阻塞。"""

    def __init__(
        self,
        grabber,
        cascade,
        recorder: _AlarmRecorder,
        streak_threshold: int,
        infer_every_n_frames: int = 1,
        annotate: bool = True,
    ):
        self._grabber = grabber
        self._cascade = cascade
        self._recorder = recorder
        self._streak = streak_threshold
        self._infer_every = max(1, int(infer_every_n_frames))
        self._annotate = annotate
        self._stopped = False
        self._last_idx = -1
        self._latest_result: tuple[int, np.ndarray, list[FallEvent]] | None = None
        self._frames_processed = 0
        self._t0 = time.time()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def _loop(self):
        while not self._stopped:
            # 先尝试读: 如果 grabber 已 EOF 但队列还有帧, 仍要继续消化
            latest = self._grabber.read_latest()
            if latest is None:
                if self._grabber.is_stopped:
                    break
                time.sleep(0.003)
                continue
            idx, frame_bgr = latest
            if idx == self._last_idx:
                if self._grabber.is_stopped:
                    break
                time.sleep(0.002)
                continue
            self._last_idx = idx
            try:
                # 必须 copy: cv2.VideoCapture 的解码缓冲可能被下一次 read() 原地复写, 不拷的话
                # cascade 会推理到正被抓帧线程覆写的半帧 → 检测失灵。这是关键的安全快照, 勿删。
                frame = frame_bgr.copy()

                # 推入原始帧到 recorder (要在 cascade 之前, 否则 on_alarm 时 rolling 不含当前帧)
                self._recorder.push_frame(frame)

                # Cascade - 抽帧推理 (infer_every_n_frames > 1 时跳过中间帧, 节省算力)
                # cascade=None 时纯透传 (multistream enable_detection=False 走这条, 真省 YOLO 算力)
                ts = time.time() - self._t0
                if self._cascade is not None and idx % self._infer_every == 0:
                    events = self._cascade.update_frame(frame, idx, ts)
                    for ev in events:
                        if ev.is_alarm:
                            self._recorder.on_alarm(ev, ts)
                else:
                    events = []

                # 标注帧仅 file 模式 (写完整视频) 需要; live 模式 UI 在原始帧上自己叠框,
                # processor 不必每帧白拷整帧 + 画框 (热线程省 CPU/GIL)。
                if self._annotate:
                    annotated = frame.copy()
                    self._draw(annotated, events)
                else:
                    annotated = None

                with self._lock:
                    self._latest_result = (idx, annotated, events)
                    self._frames_processed += 1
            except Exception:
                # 关键: 单帧异常绝不能整死检测线程 (24/7 监控)。记日志 + 跳过 + 继续。
                # 之前没有这层保护, 任一帧抛异常 → 线程静默退出 → 检测从此不触发。
                logger.exception("processor 处理第 %s 帧异常, 跳过该帧继续", idx)
                time.sleep(0.01)

    def _draw(self, frame, events):
        draw_events(frame, events, self._streak)

    def read_latest(self):
        with self._lock:
            return self._latest_result

    @property
    def frames_processed(self):
        return self._frames_processed

    @property
    def t0(self):
        return self._t0

    def stop(self, join_timeout: float = 3.0):
        self._stopped = True
        # join: 确保推理线程在 recorder.finalize() 之前真正退出, 不再触碰 recorder
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=join_timeout)
