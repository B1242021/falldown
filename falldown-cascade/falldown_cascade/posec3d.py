"""
PoseC3D 跌倒分类器 — falldown-cascade 唯一时序分类器。

设计要点:
  - 权重来自 MMAction2 官方 NTU RGB+D 60 数据集训练（93.6% top-1 accuracy）
  - 输入是 pose heatmap volume 而非 graph，对 pose 噪声更鲁棒
  - 跨数据集泛化更强
  - "falling down" 是 NTU60 的 class 42，有明确的独立类别

接口约定: `window_size` property + `classify_sequence(seq, (w,h))`
返回 schema: {action, confidence, probs, mature, is_fall}
其中 probs["Fall Down"] 由 NTU60 "falling down" 概率映射而来 (cascade 直接读这一项)。
2026-05-12 起 tsstg.pth (GajuuzZ ST-GCN, 7 类) 已下线: 实测 FP 过滤率仅 6% (vs 本类 59%)。

依赖:
  pip install mmaction2 mmcv-lite importlib_metadata

权重:
  从 https://download.openmmlab.com/mmaction/v1.0/skeleton/posec3d/
  slowonly_r50_8xb16-u48-240e_ntu60-xsub-keypoint/ 下载 .pth, 放到本地模型目录或自己指定
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from falldown_cascade.models import resolve_weight

# NTU RGB+D 60 action labels (官方顺序, index 0-59)
NTU60_LABELS = [
    "drink water",
    "eat meal",
    "brush teeth",
    "brush hair",
    "drop",
    "pickup",
    "throw",
    "sit down",
    "stand up",
    "clapping",
    "reading",
    "writing",
    "tear up paper",
    "put on jacket",
    "take off jacket",
    "put on shoe",
    "take off shoe",
    "put on glasses",
    "take off glasses",
    "put on hat",
    "take off hat",
    "cheer up",
    "hand wave",
    "kicking something",
    "reach into pocket",
    "hopping",
    "jump up",
    "phone call",
    "play with phone",
    "type on keyboard",
    "point to something",
    "taking selfie",
    "check time",
    "rub two hands",
    "nod head/bow",
    "shake head",
    "wipe face",
    "salute",
    "put palms together",
    "cross hands in front",
    "sneeze/cough",
    "staggering",
    "falling down",
    "touch head",
    "touch chest",
    "touch back",
    "touch neck",
    "nausea/vomiting",
    "fan self",
    "punch/slap",
    "kicking",
    "pushing",
    "pat on back",
    "point finger",
    "hugging",
    "give something",
    "touch other's pocket",
    "handshaking",
    "walking towards",
    "walking apart",
]
_WINDOW_SIZE = 30
# 二分类 fine-tuned 权重的标签约定。
_BINARY_LABELS = ["Non-Fall", "Fall Down"]
_BINARY_FALL_IDX = 1
# probs dict 把 NTU60 "falling down" 映射为 "Fall Down" 键, cascade 直接读 probs["Fall Down"]。
# 其他非跌倒类保留 NTU60 原名。


class PoseC3DClassifier:
    """PoseC3D (ResNet3dSlowOnly + I3DHead) on NTU60 keypoint, 60 类动作识别。

    用法:

        cascade = FallCascade(
            pose_kpts_provider=YoloPoseProvider(),
            stgcn_classifier=PoseC3DClassifier(weight_path="path/to/posec3d.pth"),
        )
    """

    def __init__(
        self,
        weight_path: "str | Path | None" = None,
        device: str = "auto",
        window_size: int = _WINDOW_SIZE,
        # 检测器类别数与标签 — NTU60 (60 类) 兼容预训权重默认; 用 fine-tune 二分类权重时
        # 传 num_classes=2, 或留 None 让 _ensure_model 从 ckpt 元数据自动检测。
        num_classes: int | None = None,
        labels: list[str] | None = None,
        heatmap_size: int = 64,
        num_target_frames: int = 48,
        gaussian_sigma: float = 0.6,
    ) -> None:
        if weight_path is None:
            self._weight_path = resolve_weight("posec3d_ntu60_xsub_kpt.pth")
        else:
            self._weight_path = Path(weight_path)
        # 类别数 / 标签: 留 None 推迟到 _ensure_model 里, 优先从 ckpt 元数据读。
        self._num_classes = num_classes  # 可能为 None, _ensure_model 里 fallback 60
        self._labels = list(labels) if labels is not None else None
        self._fall_idx: int | None = None  # _ensure_model 里根据 labels 计算
        self._device = self._resolve_device(device)
        self._window_size = window_size
        self._h = self._w = heatmap_size
        self._T = num_target_frames
        self._sigma = gaussian_sigma
        self._model: nn.Module | None = None
        self._lock = threading.Lock()

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    @property
    def window_size(self) -> int:
        return self._window_size

    # ─── cascade 调用接口: reset() ───
    def reset(self) -> None:
        pass  # PoseC3D 没有 per-track 流式状态, cascade 每次都传完整序列

    # ─── cascade 调用接口: drop_track() ───
    def drop_track(self, track_id: int) -> None:
        pass

    # ─── 模型加载 ─────────────────────────────────────
    def _ensure_model(self) -> nn.Module:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            # ─── mmaction 1.2 / transformers 4.40+ / NumPy 2.x 兼容补丁 ────────────
            # mmaction 1.2.0 的 mmaction.models.__init__ 链式 import 整个子包树,
            # 路径上有几个不兼容点会让 PoseC3D 也炸 (即便它用不到 multimodal/localizers):
            #   1) transformers 4.40+ 把 apply_chunking_to_forward / find_pruneable_heads_and_indices
            #      / prune_linear_layer 从 modeling_utils 搬到 pytorch_utils,
            #      但 mmaction.models.multimodal.vindlu.modeling_bert 仍 import 旧位置
            #   2) NumPy 2.x 移除 np.Inf 别名, mmaction 1.2 仍引用
            #   3) mmaction.models.localizers/drn 漏装 (pip 包 bug),
            #      mmaction.models.multimodal/vindlu 需要 timm
            # 全部 stub 掉, 让 mmaction.__init__ 跑通; PoseC3D 真正用到的只有 backbones + heads。
            try:
                import transformers.modeling_utils as _tmu

                try:
                    import transformers.pytorch_utils as _tpu
                except ImportError:
                    _tpu = None
                _stubs = {
                    "apply_chunking_to_forward": lambda forward_fn, chunk_size, chunk_dim, *t: (
                        forward_fn(*t)
                    ),
                    "find_pruneable_heads_and_indices": lambda heads, n_heads, head_size, already: (
                        set(),
                        [],
                    ),
                    "prune_linear_layer": lambda layer, index, dim=0: layer,
                }
                for _sym in (
                    "apply_chunking_to_forward",
                    "find_pruneable_heads_and_indices",
                    "prune_linear_layer",
                ):
                    if hasattr(_tmu, _sym):
                        continue
                    if _tpu is not None and hasattr(_tpu, _sym):
                        setattr(_tmu, _sym, getattr(_tpu, _sym))
                    else:
                        setattr(_tmu, _sym, _stubs[_sym])
            except ImportError:
                pass  # 没装 transformers, 让 mmaction 自己抛真错
            import numpy as _np

            if not hasattr(_np, "Inf"):
                _np.Inf = _np.inf
            import sys as _sys
            import types as _types

            for _stub_pkg in ("mmaction.models.localizers", "mmaction.models.multimodal"):
                if _stub_pkg in _sys.modules:
                    continue
                _m = _types.ModuleType(_stub_pkg)
                _m.__path__ = []  # 标识为 package, 否则 `from x import *` 报错
                _sys.modules[_stub_pkg] = _m
            # ───────────────────────────────────────────────────────────────────
            try:
                from mmaction.models.backbones.resnet3d_slowonly import ResNet3dSlowOnly
                from mmaction.models.heads.i3d_head import I3DHead
            except ImportError as e:
                raise ImportError(
                    "PoseC3DClassifier 需要 mmaction2。请安装:\n"
                    "  pip install mmaction2 mmcv-lite importlib_metadata\n"
                    "  (Windows/NumPy 2.x 可能需要手动 patch: "
                    "mmaction.datasets.transforms.pose_transforms 里的 np.Inf → np.inf)"
                ) from e

            if not self._weight_path.exists():
                raise FileNotFoundError(
                    f"PoseC3D 权重不存在: {self._weight_path}\n"
                    "  下载: https://download.openmmlab.com/mmaction/v1.0/skeleton/posec3d/"
                    "slowonly_r50_8xb16-u48-240e_ntu60-xsub-keypoint/"
                    "slowonly_r50_8xb16-u48-240e_ntu60-xsub-keypoint_20220815-38db104b.pth"
                )

            print(f"[PoseC3DClassifier] loading: {self._weight_path} on {self._device}")

            # 先加载 ckpt 探元数据 (num_classes / labels), 再按正确类别数构造模型
            sd_full = torch.load(
                str(self._weight_path), map_location=self._device, weights_only=True
            )
            ckpt_num_classes = sd_full.get("num_classes") if isinstance(sd_full, dict) else None
            if self._num_classes is None:
                self._num_classes = ckpt_num_classes or 60
            elif ckpt_num_classes and ckpt_num_classes != self._num_classes:
                print(
                    f"[PoseC3DClassifier] WARN: user 给 num_classes={self._num_classes} "
                    f"但 ckpt 元数据是 {ckpt_num_classes}, 以 ckpt 为准"
                )
                self._num_classes = ckpt_num_classes
            # 标签解析: 用户给 > ckpt 元数据 > num_classes-driven 默认
            if self._labels is None:
                ckpt_labels = sd_full.get("labels") if isinstance(sd_full, dict) else None
                if ckpt_labels:
                    self._labels = list(ckpt_labels)
                elif self._num_classes == 60:
                    self._labels = NTU60_LABELS
                elif self._num_classes == 2:
                    self._labels = list(_BINARY_LABELS)
                else:
                    self._labels = [f"class_{i}" for i in range(self._num_classes)]
            # 定位跌倒类索引 (cascade 读 probs["Fall Down"])。按 labels 实际内容查,
            # 而不是写死索引 42: NTU60 用别名 "falling down"; 自定义标签若两个别名都
            # 没有就报错, 不再静默回退到 42 指向错误的类。
            self._fall_idx = None
            for alias in ("Fall Down", "falling down"):
                if alias in self._labels:
                    self._fall_idx = self._labels.index(alias)
                    break
            if self._fall_idx is None:
                raise ValueError("labels 里必须包含 'Fall Down' (或 NTU60 别名 'falling down') 类别")

            num_classes = self._num_classes  # 闭包捕获 (避免 _PoseC3D 内引用 self)

            class _PoseC3D(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.backbone = ResNet3dSlowOnly(
                        depth=50,
                        pretrained=None,
                        in_channels=17,
                        base_channels=32,
                        num_stages=3,
                        out_indices=(2,),
                        stage_blocks=(4, 6, 3),
                        conv1_stride_s=1,
                        pool1_stride_s=1,
                        inflate=(0, 1, 1),
                        spatial_strides=(2, 2, 2),
                        temporal_strides=(1, 1, 2),
                        dilations=(1, 1, 1),
                    )
                    self.cls_head = I3DHead(
                        in_channels=512,
                        num_classes=num_classes,
                        dropout_ratio=0.5,
                        average_clips="prob",
                    )
                    self._pool = nn.AdaptiveAvgPool3d(1)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    feat = self.backbone(x)
                    if isinstance(feat, (list, tuple)):
                        feat = feat[-1]
                    pool = self._pool(feat).flatten(1)
                    if self.cls_head.dropout is not None:
                        pool = self.cls_head.dropout(pool)
                    return self.cls_head.fc_cls(pool)

            model = _PoseC3D().to(self._device).eval()
            # sd_full 已在上面预加载; 二次 load 避免重复 IO
            sd = sd_full
            state = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
            msg = model.load_state_dict(state, strict=False)
            if msg.missing_keys or msg.unexpected_keys:
                # 预期可能有少量 meta 键不匹配，记录但不报错
                print(
                    f"[PoseC3DClassifier] load missing={len(msg.missing_keys)} "
                    f"unexpected={len(msg.unexpected_keys)}"
                )
            self._model = model
            print("[PoseC3DClassifier] loaded")
            return self._model

    # ─── keypoints → heatmap volume ─────────────────────
    def _keypoints_to_heatmap(
        self,
        kpts_seq: np.ndarray,
        frame_size: tuple[int, int],
    ) -> np.ndarray:
        """(30, 17, 3) + (w, h) → (17, T, H, W) = (17, 48, 64, 64) 默认。"""
        T_in = kpts_seq.shape[0]
        # UniformSample: 30 → num_target_frames (默认 48)
        idx = np.linspace(0, T_in - 1, self._T).round().astype(int)
        seq = kpts_seq[idx]  # (T, 17, 3)

        w_img, h_img = frame_size
        xs = seq[:, :, 0] / max(w_img, 1) * self._w
        ys = seq[:, :, 1] / max(h_img, 1) * self._h
        scores = seq[:, :, 2]

        yy, xx = np.meshgrid(np.arange(self._h), np.arange(self._w), indexing="ij")
        hm = np.zeros((17, self._T, self._h, self._w), dtype=np.float32)
        for t in range(self._T):
            for k in range(17):
                s = float(scores[t, k])
                if s < 0.1:
                    continue
                cx, cy = xs[t, k], ys[t, k]
                if cx < 0 or cx >= self._w or cy < 0 or cy >= self._h:
                    continue
                g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * self._sigma**2))
                hm[k, t] = np.maximum(hm[k, t], (g * s).astype(np.float32))
        return hm

    # ─── 一次性分类 (cascade 调用接口) ──────────────────
    def classify_sequence(
        self,
        keypoints_seq: np.ndarray,
        frame_size: tuple[int, int],
    ) -> dict:
        """输入 (window_size, 17, 3) 关键点序列, 返回 cascade 期望的 schema dict。

        Args:
            keypoints_seq: shape (30, 17, 3) COCO 17 keypoints (x, y, score)
            frame_size: (width, height) 原图尺寸

        Returns:
            {action, confidence, probs, mature, is_fall} —
            其中 probs 字典包含一个 "Fall Down" 键 (映射自 NTU60 "falling down"),
            以及所有 60 个 NTU60 类目的原名。
        """
        if keypoints_seq.shape != (self._window_size, 17, 3):
            raise ValueError(
                f"序列必须 shape ({self._window_size}, 17, 3), 拿到 {keypoints_seq.shape}"
            )
        model = self._ensure_model()
        hm = self._keypoints_to_heatmap(keypoints_seq.astype(np.float32), frame_size)
        x = torch.from_numpy(hm).unsqueeze(0).to(self._device)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        top_idx = int(np.argmax(probs))
        top_label = self._labels[top_idx]
        # 把 NTU60 "falling down" 别名为 "Fall Down" — cascade 直接读 probs["Fall Down"]
        action_out = "Fall Down" if top_idx == self._fall_idx else top_label

        probs_dict = {lbl: float(probs[i]) for i, lbl in enumerate(self._labels)}
        probs_dict["Fall Down"] = float(probs[self._fall_idx])  # 别名, cascade 读取

        return {
            "action": action_out,
            "confidence": float(probs[top_idx]),
            "mature": True,
            "is_fall": top_idx == self._fall_idx,
            "probs": probs_dict,
        }
