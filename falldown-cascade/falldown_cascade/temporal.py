"""时序分类器接口 (Protocol) — 让用户插入自训练的 fall-vs-ADL 二分类器。

cascade 的 `stgcn_classifier` 参数接受任何满足此 Protocol 的对象 (历史命名遗留,
变量名以 stgcn_ 开头, 但接口实际不限于 ST-GCN 或 PoseC3D, 任何 skeleton 时序
分类器都行)。

内置实现:
  - `PoseC3DClassifier` (NTU60 60 类预训练) — **实验性**, 详见 README "PoseC3D 层"。
    NTU60 是通用动作分类, 不是为 fall-vs-ADL 优化的二分类器, 误报压制效果有限。

推荐的高质量实现路径:
  - 在 OmniFall / UP-Fall / Le2i / GMDCSA-24 上自训练二分类 head, 替换 NTU60 权重
"""

from __future__ import annotations

from typing import Protocol, TypedDict

import numpy as np


class TemporalVerdict(TypedDict, total=False):
    """classify_sequence 必须返回的 dict schema。

    Required keys: action, confidence, mature, probs
    Optional keys: is_fall (deprecated, 用 action == 'Fall Down' 等价判定)
    """

    action: str
    """top-1 action 标签。约定 'Fall Down' 表示判为跌倒, 其他字符串表示非跌倒。"""

    confidence: float
    """top-1 类的置信度 ∈ [0, 1]。"""

    mature: bool
    """模型是否准备好出可信判定 (False 时 cascade 走 bbox-only, 跳过时序融合)。
    通常 True; 训练不足或数据异常时可置 False 让 cascade 兜底。"""

    is_fall: bool
    """[deprecated] 与 action == 'Fall Down' 等价, 旧字段保留兼容。"""

    probs: dict[str, float]
    """所有类的概率分布 (dict). 必须含 'Fall Down' 键 (cascade 的 fall_prob_veto 用)。"""


class TemporalClassifier(Protocol):
    """skeleton 时序分类器接口。任何符合此 Protocol 的对象都可塞给
    `FallCascade(stgcn_classifier=...)`。

    实现方需提供:
      * `window_size : int` 属性 — 序列窗口长度 (帧数), cascade 用它决定回溯多少帧
      * `classify_sequence(keypoints_seq, frame_size)` 方法 — 输入序列输出 verdict

    cascade 调用时机: bbox 首次满足 streak + stillness 条件触发, 取过去 `window_size`
    帧的关键点序列调一次 (不是每帧都调)。
    """

    window_size: int
    """期望的序列窗口长度 (帧数)。cascade 的 `_frame_buffer` 会按此长度回溯。"""

    def classify_sequence(
        self,
        keypoints_seq: np.ndarray,
        frame_size: tuple[int, int],
    ) -> TemporalVerdict:
        """对一段骨架序列做时序动作分类。

        Args:
            keypoints_seq: shape `(window_size, 17, 3)` 的 float ndarray,
                每帧 17 个 COCO 关键点 `(x, y, score)`. 坐标系是原始像素。
            frame_size: 原始帧 `(W, H)`. 实现方常用于将像素坐标归一化到 `[0, 1]`。

        Returns:
            TemporalVerdict dict. action / confidence / probs 必须有,
            其中 probs 必须含 'Fall Down' 键。
        """
        ...


__all__ = ["TemporalClassifier", "TemporalVerdict"]
