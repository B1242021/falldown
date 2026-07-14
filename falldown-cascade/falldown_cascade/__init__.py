"""falldown-cascade: bbox-first fall detection with PoseC3D temporal verification."""

from falldown_cascade.cascade import FallCascade, FallEvent
from falldown_cascade.posec3d import PoseC3DClassifier, NTU60_LABELS
from falldown_cascade.pose import YoloPoseProvider
from falldown_cascade.models import resolve_weight
from falldown_cascade.temporal import TemporalClassifier, TemporalVerdict
from falldown_cascade.notifiers import Notifier, WebhookNotifier

__version__ = "0.1.0"
__all__ = [
    "FallCascade",
    "FallEvent",
    "PoseC3DClassifier",
    "NTU60_LABELS",
    "YoloPoseProvider",
    "resolve_weight",
    "TemporalClassifier",  # Protocol — 自定义时序分类器接口
    "TemporalVerdict",  # TypedDict — classify_sequence 返回 schema
    "Notifier",  # Protocol — 告警通知器接口
    "WebhookNotifier",  # 默认实现 — POST JSON 到 URL
]
