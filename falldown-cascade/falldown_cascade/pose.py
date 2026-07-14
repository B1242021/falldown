"""
默认 pose 关键点提供者：封装 ultralytics YOLO-pose，给 cascade 按 bbox 取 17 COCO keypoints。

用法::

    from falldown_cascade import YoloPoseProvider, FallCascade, PoseC3DClassifier
    provider = YoloPoseProvider()  # 默认 yolo26n-pose.pt (Ultralytics 自动下载)
    cascade = FallCascade(pose_kpts_provider=provider,
                          stgcn_classifier=PoseC3DClassifier())
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from falldown_cascade.models import try_resolve_weight


class YoloPoseProvider:
    """
    给 cascade 用的 pose provider。Callable 接口: (frame_bgr, bbox_xyxy) → (17, 3) kpts or None。

    实现：把 bbox 作 crop 送 YOLO-pose，保留置信度最高的 person，kpts remap 回原帧坐标。
    """

    def __init__(
        self,
        model: str | Path = "yolo26n-pose.pt",
        device: str | int | None = None,
        crop_pad: float = 0.15,
        min_mean_kpt_conf: float = 0.15,
        imgsz: int = 320,
    ) -> None:
        """
        Args:
            min_mean_kpt_conf: 17 个关键点平均置信度下限，低于直接丢弃（默认 0.15）
        """
        self._model_spec = str(model)
        self._device = device
        self._pad = crop_pad
        self._min_mean_kpt_conf = min_mean_kpt_conf
        self._imgsz = imgsz
        self._model: YOLO | None = None
        self._lock = threading.Lock()

    def _ensure_model(self) -> YOLO:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    # 优先用本地模型目录里已下载的副本；找不到就退回原 spec，
                    # 让 Ultralytics 按名字自动下载到它自己的缓存目录。
                    local = try_resolve_weight(self._model_spec)
                    self._model = YOLO(str(local) if local else self._model_spec)
        return self._model

    def extract_persons(self, frame_bgr: np.ndarray) -> list[dict]:
        """在全帧上跑 YOLO-pose，返回所有检测到的人：
        [{"bbox": (x1,y1,x2,y2), "kpts": (17,3) ndarray, "conf": float}, ...]

        用于 cascade 的"回溯模式" —— bbox 首次触发后回溯过去 30 帧提 pose。
        """
        model = self._ensure_model()
        predict_kwargs = {"imgsz": max(self._imgsz, 640), "verbose": False, "conf": 0.25}
        if self._device is not None:
            predict_kwargs["device"] = self._device
        # 与 bbox 同理: ultralytics 把 conf/imgsz 写进共享 predictor.args, 本类的两个 predict
        # (此处 conf=0.25 与 __call__ 的 conf=0.1) 及多路并发回溯会互相串味 → 用 _lock 串行化。
        # _ensure_model 已先释放锁, 这里重新获取不构成嵌套 (threading.Lock 非可重入)。
        with self._lock:
            results = model.predict(frame_bgr, **predict_kwargs)
        out: list[dict] = []
        if not results:
            return out
        for r in results:
            if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
                continue
            kpts_xy = r.keypoints.xy.cpu().numpy()
            kpts_conf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
            boxes_xyxy = r.boxes.xyxy.cpu().numpy()
            boxes_conf = r.boxes.conf.cpu().numpy()
            for i in range(len(boxes_xyxy)):
                k_xy = kpts_xy[i]
                if k_xy.shape != (17, 2):
                    continue
                kpts = np.zeros((17, 3), dtype=np.float32)
                kpts[:, :2] = k_xy
                if kpts_conf is not None:
                    kpts[:, 2] = kpts_conf[i]
                else:
                    kpts[:, 2] = 1.0
                if float(kpts[:, 2].mean()) < self._min_mean_kpt_conf:
                    continue
                out.append(
                    {
                        "bbox": tuple(float(v) for v in boxes_xyxy[i]),
                        "kpts": kpts,
                        "conf": float(boxes_conf[i]),
                    }
                )
        return out

    def __call__(
        self,
        frame_bgr: np.ndarray,
        bbox_xyxy: tuple[float, ...],
    ) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        bw, bh = x2 - x1, y2 - y1
        px = bw * self._pad
        py = bh * self._pad
        cx1 = int(max(0, x1 - px))
        cy1 = int(max(0, y1 - py))
        cx2 = int(min(w, x2 + px))
        cy2 = int(min(h, y2 + py))
        if cx2 - cx1 < 8 or cy2 - cy1 < 8:
            return None
        crop = frame_bgr[cy1:cy2, cx1:cx2]

        model = self._ensure_model()
        predict_kwargs = {"imgsz": self._imgsz, "verbose": False, "conf": 0.1}
        if self._device is not None:
            predict_kwargs["device"] = self._device
        with self._lock:  # 串行化共享 predictor 的"设 conf/imgsz + 推理", 见 extract_persons 注释
            results = model.predict(crop, **predict_kwargs)
        if not results:
            return None

        best = None
        best_area = -1.0
        for r in results:
            if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
                continue
            kpts_xy = r.keypoints.xy.cpu().numpy()
            kpts_conf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None
            boxes_xyxy = r.boxes.xyxy.cpu().numpy()
            for i in range(len(boxes_xyxy)):
                bx1, by1, bx2, by2 = boxes_xyxy[i]
                area = (bx2 - bx1) * (by2 - by1)
                if area <= best_area:
                    continue
                k_xy = kpts_xy[i]
                k_conf = (
                    kpts_conf[i]
                    if kpts_conf is not None
                    else np.ones(k_xy.shape[0], dtype=np.float32)
                )
                if k_xy.shape != (17, 2):
                    continue
                best = (k_xy, k_conf)
                best_area = area

        if best is None:
            return None
        k_xy, k_conf = best
        kpts = np.zeros((17, 3), dtype=np.float32)
        kpts[:, 0] = k_xy[:, 0] + cx1
        kpts[:, 1] = k_xy[:, 1] + cy1
        kpts[:, 2] = k_conf
        if float(kpts[:, 2].mean()) < self._min_mean_kpt_conf:
            return None
        return kpts
