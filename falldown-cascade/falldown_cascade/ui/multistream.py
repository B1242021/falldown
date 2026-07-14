"""多路视频流调度器 (RTSP / USB)。

每路独立线程：grabber → cascade → recorder；重量级模型 (YOLO bbox / pose / PoseC3D)
来自 _shared_models 单例，全局复用。

对外只暴露 StreamManager.snapshot_all() / slot_status() / list_alarms() 等纯读
接口；UI 层用 gr.Image(every=...) 定时拉取，不阻塞后台推理线程。
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from typing import TYPE_CHECKING

from falldown_cascade.cascade import FallCascade
from falldown_cascade.go2rtc import sanitize_stream_name
from falldown_cascade.ui._shared_models import (
    shared_bbox_model,
    shared_pose_and_stgcn,
)
from falldown_cascade.ui.runtime import (
    AlarmClip,
    _AlarmRecorder,
    _Processor,
    _StreamGrabber,
)
from falldown_cascade.ui.config_schema import PerformanceConfig, StreamConfig

if TYPE_CHECKING:
    from falldown_cascade.notifiers import Notifier


@dataclass
class _StreamSlot:
    name: str
    config: StreamConfig
    grabber: _StreamGrabber | None = None
    cascade: FallCascade | None = None
    recorder: _AlarmRecorder | None = None
    processor: _Processor | None = None
    started: bool = False
    error: str | None = None


class StreamManager:
    """N 路独立流调度器。

    设计原则：
      - add_stream() 只准备 slot；start_all() 统一起线程（重量级模型懒加载）
      - 故障隔离：单路启动失败把 error 记到 slot，不影响其他路
      - 输出隔离：每路 _AlarmRecorder 写到 output_root / sanitized_name / 子目录
      - 模型共享：bbox / pose / posec3d 都走 _shared_models 单例
    """

    def __init__(
        self,
        output_root: Path,
        perf: PerformanceConfig,
        notifier: "Notifier | None" = None,
    ):
        self._root = Path(output_root)
        self._perf = perf
        self._notifier = notifier
        self._slots: dict[str, _StreamSlot] = {}
        self._lock = threading.Lock()

    # ---- 增删 ----

    def add_stream(self, cfg: StreamConfig) -> None:
        with self._lock:
            if cfg.name in self._slots:
                raise ValueError(f"stream {cfg.name!r} already added")
            self._slots[cfg.name] = _StreamSlot(name=cfg.name, config=cfg)

    def remove_stream(self, name: str) -> None:
        with self._lock:
            slot = self._slots.pop(name, None)
        if slot is not None:
            self._stop_slot(slot)

    # ---- 启停 ----

    def start_all(self) -> dict[str, str | None]:
        """启动所有未启动的 slot；返回 {name: error_msg|None}。"""
        results: dict[str, str | None] = {}
        for name, slot in list(self._slots.items()):
            if slot.started:
                results[name] = slot.error
                continue
            results[name] = self._start_slot(slot)
        return results

    def start_stream(self, name: str) -> str | None:
        """单独启动一路 (用于 UI 运行时 add_stream 后立即起线程)。

        相比 start_all, 不会顺手重试其他还在故障的 slot — 避免新加摄像头时
        被旧的 RTSP 超时 (~30s/路) 拖慢. slot 不存在 → 返回错误字符串。
        """
        with self._lock:
            slot = self._slots.get(name)
        if slot is None:
            return f"stream {name!r} not found"
        if slot.started:
            return slot.error
        return self._start_slot(slot)

    def stop_all(self) -> None:
        with self._lock:
            slots = list(self._slots.values())
        for slot in slots:
            self._stop_slot(slot)

    # ---- 读 ----

    def names(self) -> list[str]:
        return list(self._slots.keys())

    def list_configs(self) -> list[StreamConfig]:
        """当前所有 slot 的 StreamConfig 快照, 用于 UI 持久化回 YAML。"""
        with self._lock:
            return [slot.config for slot in self._slots.values()]

    def snapshot_all(self) -> dict[str, np.ndarray | None]:
        """各路最新标注帧 (BGR ndarray)。未启动 / 还没拉到帧 → None。"""
        with self._lock:
            slots = list(self._slots.items())
        out: dict[str, np.ndarray | None] = {}
        for name, slot in slots:
            if slot.processor is None:
                out[name] = None
                continue
            latest = slot.processor.read_latest()
            out[name] = latest[1] if latest else None
        return out

    def list_alarms(self) -> dict[str, list[AlarmClip]]:
        with self._lock:
            slots = list(self._slots.items())
        return {name: list(slot.recorder.clips) if slot.recorder else [] for name, slot in slots}

    def slot_status(self) -> dict[str, dict]:
        """诊断信息，给 UI 显示用。"""
        with self._lock:
            slots = list(self._slots.items())
        out = {}
        for name, slot in slots:
            grabber_err = slot.grabber.error if slot.grabber else None
            out[name] = {
                "started": slot.started,
                "error": slot.error or grabber_err,
                "alarm_count": len(slot.recorder.clips) if slot.recorder else 0,
                "frames_processed": (slot.processor.frames_processed if slot.processor else 0),
                "source": slot.config.source,
            }
        return out

    # ---- 内部 ----

    def _start_slot(self, slot: _StreamSlot) -> str | None:
        grabber = None
        try:
            # 多路监控 7×24 场景: 永不放弃 + 指数退避
            # 头 5 次重连静默 (瞬时网络抖动), 之后标 "重连中" 给 UI 显示
            grabber = _StreamGrabber(
                slot.config.source,
                max_reconnect=None,
                soft_offline_after=5,
            )
            if not grabber.start():
                slot.error = grabber.error or "无法打开视频源"
                return slot.error
            # RTSP / 部分 USB 可能返回 0 或 nan; 兜底 25fps (用于 clip writer + pre/post 帧数)
            raw_fps = grabber.fps
            fps = raw_fps if (raw_fps and math.isfinite(raw_fps) and raw_fps > 0) else 25.0
            size = (int(grabber.w), int(grabber.h))
            if size[0] == 0 or size[1] == 0:
                grabber.stop()
                slot.error = "视频源未返回有效分辨率"
                return slot.error

            if slot.config.enable_detection:
                pose, stgcn, _ = shared_pose_and_stgcn(self._perf.enable_posec3d)
                # 告警冷却: yaml 配秒, 这里按本路实际 fps 换算成帧数
                cooldown_frames = max(1, int(self._perf.alarm_cooldown_seconds * fps))
                cascade = FallCascade(
                    bbox_model=shared_bbox_model(),
                    bbox_conf=self._perf.bbox_conf,
                    bbox_streak=self._perf.bbox_streak,
                    stillness_frames=self._perf.stillness_frames,
                    motion_threshold=self._perf.motion_threshold,
                    pose_kpts_provider=pose,
                    stgcn_classifier=stgcn,
                    stgcn_downgrade_actions=None,
                    stgcn_downgrade_min_conf=0.3,
                    stgcn_fall_prob_veto_floor=0.005,
                    falldown_class_id=self._perf.falldown_class_id,
                    alarm_cooldown=cooldown_frames,
                    notifier=self._notifier,
                    async_stgcn=True,  # 多路实时: 回溯异步, 不堵处理线程 (共享单 worker 串行化)
                )
            else:
                # 仅预览不检测：cascade=None, _Processor 跳过推理走纯透传 (真省 YOLO 算力)
                cascade = None

            safe = sanitize_stream_name(slot.name)
            slot_dir = self._root / safe
            recorder = _AlarmRecorder(slot_dir, fps, size, prefix=safe)

            processor = _Processor(
                grabber,
                cascade,
                recorder,
                streak_threshold=self._perf.bbox_streak,
                infer_every_n_frames=self._perf.infer_every_n_frames,
            )
            processor.start()

            # 关键: 上面这段启动 (打开 RTSP / 首次加载模型, 可能数秒) 在锁外进行,
            # 期间这一路可能已被 remove_stream 删掉。提交前在锁内确认 slot 仍是
            # _slots 里登记的同一个对象, 否则就地拆掉刚起的线程, 不留无法停止的孤儿。
            with self._lock:
                live = self._slots.get(slot.name) is slot
                if live:
                    slot.grabber = grabber
                    slot.cascade = cascade
                    slot.recorder = recorder
                    slot.processor = processor
                    slot.started = True
                    slot.error = None
            if not live:
                self._teardown_objects(grabber, processor, recorder)
            return None
        except Exception as e:
            # 启动中途失败时回收已分配的 grabber 线程 + VideoCapture 句柄, 避免泄漏
            if grabber is not None:
                try:
                    grabber.stop()
                except Exception:
                    pass
            slot.error = f"{type(e).__name__}: {e}"
            return slot.error

    def _stop_slot(self, slot: _StreamSlot) -> None:
        self._teardown_objects(slot.grabber, slot.processor, slot.recorder)
        slot.started = False

    @staticmethod
    def _teardown_objects(grabber, processor, recorder) -> None:
        """按 processor → grabber → recorder 顺序停掉一组流对象, 各自吞异常。
        供 _stop_slot 与 _start_slot 的孤儿回收共用。先停 processor 再 finalize
        recorder, 保证 recorder.finalize() 时已无推理线程在 push 帧。"""
        if processor is not None:
            try:
                processor.stop()
            except Exception:
                pass
        if grabber is not None:
            try:
                grabber.stop()
            except Exception:
                pass
        if recorder is not None:
            try:
                recorder.finalize()
            except Exception:
                pass
