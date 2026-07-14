"""跨 UI 模块共享的重量级模型单例。

主线程加载一次，多路监控 / 各 Tab / CLI 复用，避免重复占显存。

把这块从 app.py 提出来，是为了让 multistream.py 不反向依赖 app.py（否则
app.py import multistream + multistream import app 会循环）。
"""

from __future__ import annotations

from ultralytics import YOLO

from falldown_cascade.models import resolve_weight
from falldown_cascade.pose import YoloPoseProvider
from falldown_cascade.posec3d import PoseC3DClassifier


_BBOX_MODEL: YOLO | None = None
_POSE_PROVIDER: YoloPoseProvider | None = None
_STGCN: PoseC3DClassifier | None = None


def shared_bbox_model() -> YOLO:
    global _BBOX_MODEL
    if _BBOX_MODEL is None:
        _BBOX_MODEL = YOLO(str(resolve_weight("falldown.pt")))
        try:
            import numpy as np

            _BBOX_MODEL.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)  # 预热, 避免首帧冷推理(~0.9s)
        except Exception:
            pass
    return _BBOX_MODEL


def _warmup_models(pose: YoloPoseProvider, stgcn: PoseC3DClassifier) -> None:
    """启动时各跑一次假推理，把 cold 开销在此付清。

    实测：PoseC3D 第一次前向 = ~3.6s（cudnn 首次编译/autotune），热的才 ~111ms；
    YOLO-pose 冷加载 ~0.5s。这些若不预热，会在**首次检测命中时**的回溯里同步吃掉 →
    处理线程被堵 3~4s → proc 掉到 0.几帧，且整段占着 GIL → 连抓帧线程(src)都被饿住、
    之后回弹。预热把它挪到启动时付。预热失败不致命（大不了首次检测慢一下）。"""
    import numpy as np

    try:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        pose(frame, (100.0, 100.0, 300.0, 400.0))  # 加载 + 预热 YOLO-pose
        T = int(getattr(stgcn, "window_size", 30))
        stgcn.classify_sequence(np.zeros((T, 17, 3), dtype=np.float32), (640, 480))  # 预热 PoseC3D 前向
    except Exception:
        pass


def shared_pose_and_stgcn(enable_stgcn: bool = True):
    """返回 (pose_provider, stgcn_classifier, is_posec3d)。

    PoseC3D NTU60 唯一选项（tsstg 2026-05-12 已下线），加载失败抛错。
    第三个返回值 is_posec3d 保留为 True 以兼容老调用方。
    """
    if not enable_stgcn:
        return None, None, False
    global _POSE_PROVIDER, _STGCN
    if _POSE_PROVIDER is None:
        _POSE_PROVIDER = YoloPoseProvider()
    if _STGCN is None:
        _STGCN = PoseC3DClassifier()
        _STGCN._ensure_model()  # 提前触发加载，失败直接抛
        _warmup_models(_POSE_PROVIDER, _STGCN)  # 预热前向，把 ~3.6s cold CUDA 开销挪到启动
    return _POSE_PROVIDER, _STGCN, True
