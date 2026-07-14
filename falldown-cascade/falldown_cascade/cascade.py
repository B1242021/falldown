"""
bbox-first 跌倒检测 cascade。

设计原则（详见 README）：
  1. bbox 检测器为主信号 —— 每帧跑，命中即开始跟踪
  2. 简单 IoU 链接 —— 不依赖外部 person tracker，cascade 内部维护 bbox 链
  3. 静止确认 —— bbox 中心连续 N 帧低位移才正式报警
  4. PoseC3D + 运动学作为 FP 过滤器 ——
     **关键时机**：bbox 首次 fire 当帧才跑 pose + PoseC3D，**只一次**，覆盖过去 1 秒（30 帧）
     的已缓存原视频帧。PoseC3D 看的是"跌倒过程"（转换期骨架），不是"跌倒后静态结果"。
     之后不再跑 pose/PoseC3D，只读缓存的 verdict 做融合决策。
  5. 每帧维护 `_frame_buffer`（30 帧原始帧）供回溯使用

核心数据结构：FallEvent —— 每个 ALARM 一个；BBoxTrack —— 内部 bbox 跟踪。

时序分类器：PoseC3D NTU60 (mmaction2, Apache-2.0, "falling down" 是 class 42)。
2026-05-12 起 GajuuzZ tsstg 7 类版本已下线 (实测 FP 过滤率仅 6% vs PoseC3D 59%, 且无 License)。
PoseC3D 输出 60 类动作概率, cascade 只关心 probs["Fall Down"] (映射自 NTU60 "falling down")。
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from ultralytics import YOLO

from falldown_cascade.models import resolve_weight, try_resolve_weight

# 异步回溯 (pose+PoseC3D) 共享单 worker executor。
# 单例: 避免每路 cascade 各起线程; 单 worker: 串行化, 不并发访问 pose/PoseC3D 模型。
_STGCN_EXECUTOR: "ThreadPoolExecutor | None" = None
_STGCN_EXECUTOR_LOCK = threading.Lock()


def _get_stgcn_executor() -> ThreadPoolExecutor:
    global _STGCN_EXECUTOR
    if _STGCN_EXECUTOR is None:
        with _STGCN_EXECUTOR_LOCK:
            if _STGCN_EXECUTOR is None:
                _STGCN_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stgcn")
    return _STGCN_EXECUTOR

if TYPE_CHECKING:
    from falldown_cascade.notifiers import Notifier

_logger = logging.getLogger(__name__)

# 共享 bbox 模型 (单例, 见 ui/_shared_models) 的 predict 串行锁。
# ultralytics 的 model.predict(conf=X) 每次都把 X 写进 *同一个* self.predictor.args.conf,
# 多个 cascade (检测 tab=0.7 + 多路监控某摄像头=0.25) 并发调用时, 后调用方会把前者刚设的
# conf 覆盖掉 → 前者的 NMS 用错阈值 → 设了 0.7 却漏出 0.2~0.6 的框 (实测复现: 0.7 线程
# 在 0.25 线程干扰下泄漏 296 个 <0.7 框)。把 "设 conf + 推理" 整体锁起来保证原子。
# 注: GPU 推理本就一次只能跑一个, 串行不损失真实吞吐 (之前的"并行"其实是互相踩脏数据)。
_BBOX_PREDICT_LOCK = threading.Lock()

# 人体门控 (person-gate) 的 COCO 检测器 predict 串行锁 + person 类 id。
# fall bbox 模型只在人身上训练, 对狗/包/影子等"地面横块"会误报 fall。流程: 先出 fall 候选/
# 报警, 再把该框抠出来放大、在裁片里用 COCO 检测有没有人 —— 没人(狗/物体)就排除。
# 抠框放大让远/小目标也能判, 且只问"有没有人"(狗放大了也不是人), 不依赖把狗认成具体类。
_PERSON_PREDICT_LOCK = threading.Lock()
_COCO_PERSON_CLS = 0


# ─────────────────────────────────────────────────────
#  默认参数（启发式起点，需在真实视频上调）
# ─────────────────────────────────────────────────────
_DEFAULT_BBOX_CONF = 0.25  # bbox 触发器置信度（压低偏 recall）
_DEFAULT_PERSON_MODEL = "yolo11n.pt"  # COCO 80 类, ~5MB, models/ 缺失则自动下载
_DEFAULT_PERSON_GATE_CONF = 0.20  # 裁片里 person 检测阈值: 压低对人宽松 (狗/物给 0 → 排除)
_DEFAULT_PERSON_GATE_PAD = 0.25  # 抠报警框时四周外扩比例 (留头/肢, 提高人体可检性)
_PERSON_GATE_RECHECK = 8  # 判否后每 N 帧重判一次 (防单帧漏检把真摔永久误杀)
_DEFAULT_LINK_IOU = 0.3  # 帧间 bbox 链接 IoU 阈值
_DEFAULT_BBOX_STREAK = 5  # 连续命中 N 帧才进静止判定
_DEFAULT_STILLNESS_FRAMES = 25  # 静止确认帧数 (~1s @ 25fps)
_DEFAULT_MOTION_THRESHOLD = 0.10  # bbox 中心位移 / bbox 对角线 阈值；0.04 过严 (呼吸就触发)
_DEFAULT_TRACK_TIMEOUT = 30  # bbox track 多少帧不见就 drop
_DEFAULT_ALARM_COOLDOWN = 250  # 同 track 报警冷却 (~10s @ 25fps)


# ─────────────────────────────────────────────────────
#  数据类
# ─────────────────────────────────────────────────────


@dataclass
class FallEvent:
    """单个跌倒事件（无论是否最终 ALARM）。"""

    frame_idx: int
    timestamp: float
    bbox: tuple[float, float, float, float]
    bbox_confidence: float
    bbox_streak: int
    stillness_frames: int
    is_alarm: bool
    track_id: int
    track_alarmed: bool = False  # 此 track 历史上是否报过警（持续显示红框用）
    stgcn_action: str | None = None  # argmax 类名
    stgcn_confidence: float = 0.0  # argmax 的 softmax 值
    stgcn_fall_prob: float = 0.0  # "Fall Down" 类的绝对概率
    stgcn_downgraded: bool = False  # ST-GCN 判非跌倒导致降级
    geom_suppressed: bool = False  # 几何规则压制 (如 require_seen_upright)
    person_suppressed: bool = False  # person-gate 压制 (track 全程无 COCO person, 多半是狗/物)
    # 运动学特征（窗口 = _KIN_WINDOW 帧，归一化到 bbox 高度）
    kin_vy_max: float = 0.0  # 最大单帧下落速度 / 初始 bbox 高度
    kin_ar_flip: float = 0.0  # 长宽比翻转量 (h/w start - end, 正=站立→躺)
    kin_cy_drop: float = 0.0  # 中心 y 下降 / 初始 bbox 高度
    kin_has_spike: bool = False  # 运动学判定为"有跌倒冲击"
    kin_ay_max: float = 0.0  # 峰值垂直加速度 / bbox 高度 每帧²
    kin_slow_descent: bool = False  # ar_flip 但下降平缓 (可能是主动躺卧)
    ttr_suppressed: bool = False  # TTR 微动观察压制
    ttr_micro_energy: float = 0.0  # 观察期平均微动能量


_DEFAULT_POSE_LOOKBACK = 30  # ST-GCN 默认窗口；真正用的长度在 cascade 里由 stgcn.window_size 决定

# 运动学特征窗口 (~0.6s @ 25fps)
# 文献实测跌倒的"冲击阶段"(pre-impact 到落地) 典型持续 0.3-0.6s (Nature SciRep 2025,
# MDPI Sensors 2017)，取 15 帧窗口足够覆盖，也足够短以区分主动慢动作
_KIN_WINDOW = 15
# 特征阈值默认（根据 Problem B 校准；启动时可被构造参数覆盖）
_KIN_VY_MAX_SPIKE_DEFAULT = 0.10  # 最大单帧下落 > 10% bbox 高度 → 有冲击
_KIN_AR_FLIP_DEFAULT = 0.50  # 长宽比翻转 >0.5 → 从竖直姿态转成水平
_KIN_AY_SPIKE_DEFAULT = 0.01  # 加速度 >1% bbox 高度/帧² → 有突然冲击
_TTR_END_JOINTS = [9, 10, 15, 16]  # COCO: L/R wrist, L/R ankle


@dataclass
class _BBoxTrack:
    """单条 bbox 链 —— cascade 内部用于跨帧关联同一 falldown 候选。"""

    track_id: int
    last_bbox: tuple[float, float, float, float]
    last_conf: float
    first_frame: int
    last_frame: int
    streak: int = 0
    last_significant_motion_frame: int = 0
    last_alarm_frame: int = -(10**9)
    has_alarmed: bool = False
    bbox_history: deque = field(default_factory=lambda: deque(maxlen=90))
    # bbox 首次 fire 时回溯跑 ST-GCN 一次, 结果缓存
    stgcn_verdict: dict | None = None
    stgcn_attempted: bool = False
    # 运动学峰值（track 生命周期内）
    peak_vy: float = 0.0
    peak_ar_flip: float = 0.0
    kin_ar_baseline: float = 0.0
    max_h_w_ratio: float = 0.0  # track 历史见过的最大 h/w (用于 require_seen_upright)
    # person-gate: 报警框抠出来判是不是人 (per-track 缓存)。pass=False 默认, 报警时才查
    person_gate_pass: bool = False
    person_gate_last_check: int = -(10**9)
    peak_ay: float = 0.0  # 峰值垂直加速度
    # TTR observation state
    ttr_start_frame: int | None = None
    ttr_micro_sum: float = 0.0
    ttr_kpt_count: int = 0
    ttr_last_kpts: "np.ndarray | None" = None


# ─────────────────────────────────────────────────────
#  IoU
# ─────────────────────────────────────────────────────


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a_area = (a[2] - a[0]) * (a[3] - a[1])
    b_area = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (a_area + b_area - inter + 1e-9)


def _bbox_center(b: tuple[float, ...]) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)




def _bbox_diag(b: tuple[float, ...]) -> float:
    return float(np.hypot(b[2] - b[0], b[3] - b[1]))


# ─────────────────────────────────────────────────────
#  主类：FallCascade
# ─────────────────────────────────────────────────────


class FallCascade:
    """
    bbox-first 级联跌倒检测。

    用法（最小）::

        cascade = FallCascade()
        events = cascade.process_video("input.mp4")  # 一次性处理
        for ev in events:
            if ev.is_alarm:
                print(f"ALARM @ {ev.timestamp:.2f}s frame={ev.frame_idx}")

    用法（流式 / 自定义循环）::

        cascade = FallCascade()
        for frame in your_loop():
            events_this_frame = cascade.update_frame(frame, frame_idx, timestamp)
            ...
    """

    def __init__(
        self,
        bbox_model: "str | Path | YOLO" = "falldown.pt",
        bbox_conf: float = _DEFAULT_BBOX_CONF,
        link_iou: float = _DEFAULT_LINK_IOU,
        bbox_streak: int = _DEFAULT_BBOX_STREAK,
        stillness_frames: int = _DEFAULT_STILLNESS_FRAMES,
        motion_threshold: float = _DEFAULT_MOTION_THRESHOLD,
        track_timeout: int = _DEFAULT_TRACK_TIMEOUT,
        alarm_cooldown: int = _DEFAULT_ALARM_COOLDOWN,
        falldown_class_id: int = 0,
        # 人体门控: fall 框必须与 COCO person 框重叠才放行, 否则判为非人误报 (狗/包/影子)。
        # 仅在有 fall 候选时才跑 COCO (命中稀疏, 开销可忽略)。见 _person_gate。
        enable_person_gate: bool = True,
        person_model: "str | Path | YOLO | None" = _DEFAULT_PERSON_MODEL,
        person_gate_conf: float = _DEFAULT_PERSON_GATE_CONF,
        person_gate_pad: float = _DEFAULT_PERSON_GATE_PAD,
        # ST-GCN 验证 hook（可选）
        pose_kpts_provider: Callable[[np.ndarray, tuple[float, ...]], np.ndarray | None]
        | None = None,
        stgcn_classifier: Any | None = None,
        # 降级规则 (默认 PoseC3D 60 类的开放模式):
        #   - None:  argmax 是非 "Fall Down" 任意类 + 高置信即降级 (推荐, 60 类语义足够)
        #   - tuple: 白名单模式, 只在 argmax 属于列表才降级 (老 tsstg 7 类专用, 2026-05-12 已下线)
        stgcn_downgrade_actions: "tuple[str, ...] | None" = None,
        stgcn_downgrade_min_conf: float = 0.3,
        # Fall Down 概率兜底阈值 (reject-option framework):
        # 若 ST-GCN 输出的 "Fall Down" 类绝对概率 < 此值, 不管 argmax 是什么都降级。
        # 设 None 或 ≤ 0 关闭此规则。默认 0.005。
        stgcn_fall_prob_veto_floor: "float | None" = 0.005,
        # ST-GCN 硬覆盖阈值: 当 top-1 非 Fall 且置信度 ≥ 此值, 压倒 kin spike 直接降级。
        # 这是防止"用户坐下/弯腰产生 kin spike"误判的关键保险。默认 0.6。
        stgcn_kin_override_min_conf: float = 0.6,
        # 异步回溯: True 时把命中后的 pose+PoseC3D 回溯丢后台线程跑, 不堵处理线程
        # (避免命中瞬间 proc/src 暴跌)。verdict 异步写; 告警按 stillness(~1s) 延迟取用时通常已就绪。
        # 离线 CLI 无该时间差, 保持 False(同步)。
        async_stgcn: bool = False,
        # 运动学特征阈值
        kin_vy_max_spike: float = _KIN_VY_MAX_SPIKE_DEFAULT,
        kin_ar_flip: float = _KIN_AR_FLIP_DEFAULT,
        kin_ay_spike: float = _KIN_AY_SPIKE_DEFAULT,
        # 稀疏采样: 扩展时序感受野。None = 同 pose_lookback (密集采样);
        # 设大值 (如 125 ≈ 5s@25fps) 从长 buffer 均匀抽 pose_lookback 帧。
        frame_buffer_size: int | None = None,
        # TTR 微动观察: 静止门控后延迟 N 帧, 监测末端关节微动。
        # 0 = 禁用; >0 = 观察帧数 (如 15 ≈ 0.6s@25fps)。需要 pose_kpts_provider。
        # 判定逻辑: 跌倒后挣扎/疼痛的微动能量远高于主动躺卧 →
        #   微动 < 阈值 = 静态躺卧 → 压制; 微动 ≥ 阈值 = 跌倒后反应 → 保留
        observation_window: int = 0,
        ttr_micro_threshold: float = 0.04,
        # 几何确认层: 要求 track 历史曾见过"直立"姿态才允许触发 alarm。
        # 防"开局就躺/在沙发上休息"这类 FP (bbox 检到躺姿就 fire), 对真摔无影响
        # (真摔必然先有直立 frame)。默认 False 不破坏现有行为。
        geom_require_seen_upright: bool = False,
        geom_upright_ar_thresh: float = 1.2,  # h/w > 1.2 算"直立过"
        # 告警通知器 (可选): 实现 Notifier Protocol 的对象
        # (如 falldown_cascade.notifiers.WebhookNotifier)。
        # alarm 触发时调用 notifier.notify(event); 异常被吞 (永不阻塞主流水线)。
        notifier: "Notifier | None" = None,
    ) -> None:
        """
        Args:
            bbox_model: YOLO 跌倒检测器权重文件名（按 resolve_weight 搜索）、绝对路径，
                        或已加载的 ultralytics.YOLO 实例（便于在 UI 中跨 submit 复用）
            bbox_conf: 触发器置信度阈值
            link_iou: 帧间 bbox 链接 IoU 阈值
            bbox_streak: 连续命中 N 帧才进静止判定
            stillness_frames: 触发后静止 N 帧才报警
            motion_threshold: bbox 中心位移 / bbox 对角线 的"显著运动"阈值
            track_timeout: bbox track 多少帧不见就 drop
            alarm_cooldown: 同一 track 报警冷却帧数
            falldown_class_id: bbox 检测器的跌倒类 id（默认 0）
            pose_kpts_provider: 可选 callable(frame, bbox) → (17,3) keypoints or None
                                若提供且 stgcn_classifier 也提供，触发时会跑 ST-GCN 验证
            stgcn_classifier: 可选 PoseC3DClassifier 实例 (NTU60 60 类)
            stgcn_downgrade_actions: argmax 属于此列表且置信度 ≥ min_conf → 降级。
                                     默认 None —— 开放模式 (PoseC3D 60 类语义足够覆盖)。
            stgcn_downgrade_min_conf: 降级所需的置信度下限，默认 0.3。
            kin_vy_max_spike: 运动学下落冲击阈值（归一化到 bbox 高度的单帧下移峰值），默认 0.10。
            kin_ar_flip: 长宽比翻转阈值（h/w 从 baseline 最大下降量），默认 0.50。
            kin_ay_spike: 加速度冲击阈值 (归一化, 默认 0.01)。
            frame_buffer_size: 帧缓冲区大小。None = 密集; >pose_lookback 启用稀疏采样。
            observation_window: TTR 微动观察帧数。0 = 禁用; 15 ≈ 0.6s@25fps。
            ttr_micro_threshold: TTR 微动判定阈值 (默认 0.04)。微动 < 阈值 → 压制。

        融合决策 (ready 时才触发):
          - ST-GCN 无投票 (buffer 未满 / pose 提取失败) → 保留 bbox 告警
          - kin spike (运动学强 TP 信号) → 保留 bbox 告警
          - ST-GCN argmax ∈ downgrade_actions 且 conf ≥ min_conf → 降级 (过滤 FP)
          - 其他情况 → 保留 bbox 告警
        设计原则: ST-GCN 是纯 FP 过滤器, 永不伤 TP。它不确定时直接退回 bbox 判定。
        """
        if isinstance(bbox_model, YOLO):
            self._bbox_model = bbox_model
        else:
            bbox_path = Path(bbox_model)
            if not bbox_path.is_absolute() and not bbox_path.exists():
                bbox_path = resolve_weight(str(bbox_model))
            self._bbox_model = YOLO(str(bbox_path))

        self._bbox_conf = bbox_conf
        self._link_iou = link_iou
        self._bbox_streak = bbox_streak
        self._stillness_frames = stillness_frames
        self._motion_threshold = motion_threshold
        self._track_timeout = track_timeout
        self._alarm_cooldown = alarm_cooldown
        self._falldown_cls_id = falldown_class_id

        # 人体门控: 延迟加载 COCO 检测器 (首个 fall 候选出现时才加载/推理)。
        self._enable_person_gate = bool(enable_person_gate)
        self._person_gate_conf = person_gate_conf
        self._person_gate_pad = person_gate_pad
        self._person_model_spec = person_model
        self._person_model: "YOLO | None" = (
            person_model if isinstance(person_model, YOLO) else None
        )
        self._person_model_failed = False
        self._person_model_init_lock = threading.Lock()

        self._pose_provider = pose_kpts_provider
        self._stgcn = stgcn_classifier
        self._async_stgcn = bool(async_stgcn)
        self._downgrade_actions = stgcn_downgrade_actions
        self._downgrade_min_conf = stgcn_downgrade_min_conf
        self._fall_prob_veto = stgcn_fall_prob_veto_floor
        self._kin_override_conf = stgcn_kin_override_min_conf
        self._kin_vy_thresh = kin_vy_max_spike
        self._kin_ar_thresh = kin_ar_flip
        self._kin_ay_thresh = kin_ay_spike
        self._observation_window = observation_window
        self._ttr_micro_threshold = ttr_micro_threshold
        self._geom_require_seen_upright = geom_require_seen_upright
        self._geom_upright_ar_thresh = geom_upright_ar_thresh
        self._notifier = notifier
        self._pose_lookback = (
            int(stgcn_classifier.window_size)
            if stgcn_classifier is not None and hasattr(stgcn_classifier, "window_size")
            else _DEFAULT_POSE_LOOKBACK
        )

        # 原视频帧环形 buffer, 供 bbox 首次 fire 时回溯提 pose
        _buf_size = frame_buffer_size if frame_buffer_size is not None else self._pose_lookback
        self._frame_buffer: deque[tuple[int, np.ndarray]] = deque(maxlen=_buf_size)

        self._tracks: dict[int, _BBoxTrack] = {}
        self._next_track_id = 0

    # ─── 状态管理 ───────────────────────────────────────
    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 0
        self._frame_buffer.clear()
        if self._stgcn is not None:
            self._stgcn.reset()

    # ─── bbox 检测 ──────────────────────────────────────
    def _detect_bboxes(self, frame: np.ndarray) -> list[tuple[tuple[float, ...], float]]:
        """返回 [(bbox_xyxy, conf), ...]，只含 falldown_class_id 类。"""
        # 锁住 "设 conf + 推理": 共享模型的 predictor.args.conf 是全局可变状态, 不锁则会被
        # 另一路并发 predict(别的 conf) 覆盖 → 本次用错阈值 (见 _BBOX_PREDICT_LOCK 注释)。
        with _BBOX_PREDICT_LOCK:
            results = self._bbox_model.predict(frame, conf=self._bbox_conf, verbose=False)
        out: list[tuple[tuple[float, ...], float]] = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls.item())
                if cls_id != self._falldown_cls_id:
                    continue
                conf = float(box.conf.item())
                # 二道防线: 即便上面的阈值因任何原因没生效 (并发踩脏等), 也按本 cascade 自己的
                # _bbox_conf 在 Python 侧再过滤一次, 保证绝不放过低于阈值的框 (纯保险, 锁住后通常 no-op)。
                if conf < self._bbox_conf:
                    continue
                xyxy = tuple(float(v) for v in box.xyxy[0].cpu().numpy())
                out.append((xyxy, conf))
        return out

    # ─── 人体门控 (挡狗/包/影子等非人横块) ──────────────
    # 流程: 先出 fall 候选→进 streak/stillness→"快报警"那一下, 才把报警框抠出来判里面是不是人,
    # 不是人就排除。只在报警时跑一次 (per-track 缓存), 且只跑一小块裁片 —— 高效。
    def _ensure_person_model(self) -> "YOLO | None":
        """延迟加载 COCO 人体检测器。

        失败则永久 fail-open (放行): 这是安全系统, 漏挡一个 FP 远好过憋掉一次真摔。
        """
        if self._person_model is not None or self._person_model_failed:
            return self._person_model
        with self._person_model_init_lock:
            if self._person_model is None and not self._person_model_failed:
                try:
                    spec = self._person_model_spec
                    local = try_resolve_weight(str(spec))
                    self._person_model = YOLO(str(local) if local else str(spec))
                except Exception as e:  # noqa: BLE001 门控不可用时降级放行, 不能拖垮检测
                    _logger.warning(
                        "person-gate 模型加载失败, 门控降级为放行 (fail-open): %s", e
                    )
                    self._person_model_failed = True
        return self._person_model

    def _box_has_person(self, frame: np.ndarray, box: tuple[float, ...]) -> bool:
        """把 box 抠出来 (四周外扩 padding) 在裁片里检测有没有人。

        用户设计: fall 框先有, 再回头判框里是不是人 —— 抠框放大让远/小目标变大, 只问
        "有没有人"(狗放大了也不是人), 比整帧 COCO 稳、又只跑一小块更省。
        模型不可用 / 裁片为空 → True (fail-open, 不压制: 安全系统宁放 FP 不憋真摔)。
        """
        model = self._ensure_person_model()
        if model is None:
            return True
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        px = (x2 - x1) * self._person_gate_pad
        py = (y2 - y1) * self._person_gate_pad
        cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        cx2, cy2 = min(w, int(x2 + px)), min(h, int(y2 + py))
        if cx2 <= cx1 or cy2 <= cy1:
            return True
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return True
        with _PERSON_PREDICT_LOCK:
            results = model.predict(
                crop,
                conf=self._person_gate_conf,
                classes=[_COCO_PERSON_CLS],
                verbose=False,
            )
        return any(r.boxes is not None and len(r.boxes) > 0 for r in results)

    def detect_fall_boxes(
        self, frame: np.ndarray
    ) -> list[tuple[tuple[float, ...], float]]:
        """单图跌倒检测 (无 track): 出 fall 框后逐个抠框判是不是人, 不是人 (狗/物) 就排除。"""
        boxes = self._detect_bboxes(frame)
        if not self._enable_person_gate or not boxes:
            return boxes
        return [(b, c) for (b, c) in boxes if self._box_has_person(frame, b)]

    # ─── 链接 bbox 到 track ────────────────────────────
    def _link_or_create(
        self,
        dets: list[tuple[tuple[float, ...], float]],
        frame_idx: int,
    ) -> dict[int, tuple[tuple[float, ...], float]]:
        """
        把本帧 dets 关联到现存 track，必要时创建新 track。
        返回 {track_id: (bbox, conf)}。
        """
        # 简化关联：每个 det 找 IoU 最大的现存 track
        # 同时要求 frame_idx 非倒退（0 <= gap <= timeout）；frame_idx 重置
        # （例如同一 cascade 处理新视频）时直接视为 track 失效
        active = [
            t for t in self._tracks.values() if 0 <= frame_idx - t.last_frame <= self._track_timeout
        ]
        used_tracks: set[int] = set()
        result: dict[int, tuple[tuple[float, ...], float]] = {}

        for bbox, conf in dets:
            best_tid = -1
            best_iou = self._link_iou
            for t in active:
                if t.track_id in used_tracks:
                    continue
                iou = _iou(bbox, t.last_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = t.track_id
            if best_tid >= 0:
                used_tracks.add(best_tid)
                result[best_tid] = (bbox, conf)
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[tid] = _BBoxTrack(
                    track_id=tid,
                    last_bbox=bbox,
                    last_conf=conf,
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    last_significant_motion_frame=frame_idx,
                )
                result[tid] = (bbox, conf)

        return result

    # ─── 主管线（每帧调用） ─────────────────────────────
    def update_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp: float,
    ) -> list[FallEvent]:
        """
        处理一帧。返回本帧产生的 FallEvent 列表（含 streak/stillness 中状态 + 真 ALARM）。

        若想只拿真 ALARM：[ev for ev in events if ev.is_alarm]
        """
        # 必须 copy: 本 buffer 给"回溯 pose"留底, 而调用方 (如 cli.py) 会在 update_frame
        # 之后往同一 frame 上画框 → 不拷会污染回溯帧。库不能假设调用方不改帧。
        self._frame_buffer.append((frame_idx, frame.copy()))

        dets = self._detect_bboxes(frame)
        linked = self._link_or_create(dets, frame_idx)

        events: list[FallEvent] = []

        for tid, (bbox, conf) in linked.items():
            t = self._tracks[tid]
            t.bbox_history.append((frame_idx, bbox, conf))

            # 每帧更新运动学峰值
            self._update_kinematic_peaks(t, bbox)

            # bbox 首次 fire + buffer 满 → 回溯过去 1s 跑 pose+PoseC3D 一次。
            # async(UI): 丢共享后台 worker 跑, 不堵处理线程 (命中瞬间 proc/src 不暴跌);
            # sync(CLI 离线): 直接跑。stgcn_attempted 在派发处就置, 防止 worker 没跑完前重复派发。
            if (
                not t.stgcn_attempted
                and self._pose_provider is not None
                and self._stgcn is not None
            ):
                buf = list(self._frame_buffer)
                if len(buf) >= self._pose_lookback:
                    t.stgcn_attempted = True
                    if self._async_stgcn:
                        _get_stgcn_executor().submit(
                            self._retroactive_stgcn, t, bbox, frame.shape, buf
                        )
                    else:
                        self._retroactive_stgcn(t, bbox, frame.shape, buf)

            # 运动度量
            old_cx, old_cy = _bbox_center(t.last_bbox)
            new_cx, new_cy = _bbox_center(bbox)
            disp = float(np.hypot(new_cx - old_cx, new_cy - old_cy))
            diag = max(_bbox_diag(bbox), 1.0)
            motion_ratio = disp / diag

            if motion_ratio > self._motion_threshold:
                t.last_significant_motion_frame = frame_idx

            t.last_bbox = bbox
            t.last_conf = conf
            t.last_frame = frame_idx
            t.streak += 1

            # 报警判定
            cooldown_ok = (frame_idx - t.last_alarm_frame) > self._alarm_cooldown
            still_dur = frame_idx - t.last_significant_motion_frame
            ready = (
                t.streak >= self._bbox_streak
                and still_dur >= self._stillness_frames
                and cooldown_ok
            )

            ev = FallEvent(
                frame_idx=frame_idx,
                timestamp=timestamp,
                bbox=bbox,
                bbox_confidence=conf,
                bbox_streak=t.streak,
                stillness_frames=int(still_dur),
                is_alarm=False,
                track_id=tid,
                track_alarmed=t.has_alarmed,
            )

            if ready:
                # 运动学特征
                kin = self._kinematic_signals(t)
                ev.kin_vy_max = kin["vy_max"]
                ev.kin_ar_flip = kin["ar_flip"]
                ev.kin_cy_drop = kin["cy_drop"]
                ev.kin_has_spike = kin["has_spike"]
                ev.kin_ay_max = kin["ay_max"]
                ev.kin_slow_descent = kin["slow_descent"]

                # 读 bbox 首次 fire 时缓存的 ST-GCN verdict
                v = t.stgcn_verdict
                has_stgcn_vote = v is not None
                if has_stgcn_vote:
                    ev.stgcn_action = v["action"]
                    ev.stgcn_confidence = v["confidence"]
                    ev.stgcn_fall_prob = float(v.get("probs", {}).get("Fall Down", 0.0))

                # 融合决策 (两层降级 + kin 作为 TP 备用):
                #   1. 无 stgcn/无投票 → 保留 (bbox 告警通过)
                #   2. ST-GCN **硬覆盖** (高置信非 Fall ≥ override_conf, 或 fall_prob 极低
                #      < veto_floor) → 降级, 压倒 kin (防止坐下/弯腰产生 kin spike 误报)
                #   3. kin spike → 保留 (备用 TP 强信号, 仅在 ST-GCN 不够确信时生效)
                #   4. ST-GCN 中等置信非 Fall (conf ≥ min_conf) → 降级
                #   5. 其他 → 保留
                if self._stgcn is None or not has_stgcn_vote:
                    pass
                else:
                    action = v["action"]
                    conf = float(v["confidence"])
                    if self._downgrade_actions is None:
                        eligible = action != "Fall Down"
                    else:
                        eligible = action in self._downgrade_actions
                    veto = (
                        self._fall_prob_veto is not None
                        and self._fall_prob_veto > 0
                        and action != "Fall Down"
                        and ev.stgcn_fall_prob < self._fall_prob_veto
                    )
                    hard_override = (eligible and conf >= self._kin_override_conf) or veto
                    if hard_override:
                        ev.stgcn_downgraded = True
                    elif kin["has_spike"]:
                        pass  # kin 强信号, ST-GCN 不够确信时保留
                    elif eligible and conf >= self._downgrade_min_conf:
                        ev.stgcn_downgraded = True

                # 几何确认层: 没见过直立 → 多半是"开局就躺" FP, 压制
                if (
                    self._geom_require_seen_upright
                    and t.max_h_w_ratio < self._geom_upright_ar_thresh
                ):
                    ev.geom_suppressed = True

                # 人体门控 (用户设计): 快报警时把报警框抠出来判里面是不是人, 不是人 (狗/物) 就压制。
                # per-track 缓存: 判过人就不再查; 判否则每 _PERSON_GATE_RECHECK 帧重判 (防单帧漏检永久误杀)。
                if self._enable_person_gate and not t.person_gate_pass:
                    if frame_idx - t.person_gate_last_check >= _PERSON_GATE_RECHECK:
                        t.person_gate_pass = self._box_has_person(frame, bbox)
                        t.person_gate_last_check = frame_idx
                    if not t.person_gate_pass:
                        ev.person_suppressed = True

                should_alarm = (
                    not ev.stgcn_downgraded
                    and not ev.geom_suppressed
                    and not ev.person_suppressed
                )

                # TTR 微动观察 (kinematic spike 存在时跳过 — 运动学已确认跌倒)
                if (
                    should_alarm
                    and self._observation_window > 0
                    and self._pose_provider is not None
                    and not kin["has_spike"]
                ):
                    if t.ttr_start_frame is None:
                        t.ttr_start_frame = frame_idx
                    if frame_idx - t.ttr_start_frame < self._observation_window:
                        self._update_ttr_micro(t, frame, bbox)
                        should_alarm = False
                    else:
                        ev.ttr_micro_energy = t.ttr_micro_sum / max(t.ttr_kpt_count, 1)
                        if ev.ttr_micro_energy < self._ttr_micro_threshold:
                            ev.ttr_suppressed = True
                            should_alarm = False

                if should_alarm:
                    ev.is_alarm = True
                    t.last_alarm_frame = frame_idx
                    t.has_alarmed = True
                    ev.track_alarmed = True
                    if self._notifier is not None:
                        try:
                            self._notifier.notify(ev)
                        except Exception:
                            # 通知失败永不阻塞主流水线
                            _logger.exception("notifier.notify raised")

            events.append(ev)

        # 未链接到的 track：streak 衰减
        for t in self._tracks.values():
            if t.last_frame != frame_idx:
                # 本帧没看见这个 track
                t.streak = max(0, t.streak - 1)

        # 清理超时 track；frame_idx 倒退（新视频）导致 gap 为负也一并清掉
        for tid in list(self._tracks.keys()):
            gap = frame_idx - self._tracks[tid].last_frame
            if gap > self._track_timeout or gap < 0:
                del self._tracks[tid]

        return events

    # ─── 回溯式 pose+ST-GCN (bbox 首次 fire 时跑一次) ───
    def _retroactive_stgcn(
        self,
        track: _BBoxTrack,
        current_bbox: tuple[float, ...],
        frame_shape: tuple[int, ...],
        buf: "list[tuple[int, np.ndarray]]",
    ) -> None:
        """[同步或后台 worker] 用当前 bbox 作 crop 在 buf 的过去 _pose_lookback 帧上提 pose,
        序列喂 PoseC3D 分类一次, 结果写 track.stgcn_verdict。

        仅围绕 bbox 检到的那个人做时序判断, 不做全帧 pose。
        buf 由调用方快照传入 (已确认 len >= pose_lookback, 已置 stgcn_attempted)。
        """
        if len(buf) < self._pose_lookback:
            return

        # 稀疏采样: buffer 比 pose_lookback 长时均匀抽帧 (TSN 式)
        if len(buf) > self._pose_lookback:
            indices = np.linspace(0, len(buf) - 1, self._pose_lookback).round().astype(int)
            sampled = [buf[i] for i in indices]
        else:
            sampled = buf[-self._pose_lookback :]

        seq: list[np.ndarray] = []
        for _past_idx, past_frame in sampled:
            kpts = self._pose_provider(past_frame, current_bbox)
            if kpts is None:
                if seq:
                    seq.append(seq[-1])
            elif kpts.shape == (17, 3):
                seq.append(kpts.astype(np.float32, copy=False))

        if len(seq) < self._pose_lookback:
            return

        arr = np.stack(seq[-self._pose_lookback :], axis=0)
        h, w = frame_shape[:2]
        try:
            track.stgcn_verdict = self._stgcn.classify_sequence(arr, (w, h))
        except Exception as e:
            # 任何分类器异常 (含 mmaction/torch 那条历史脆弱栈) 都降级为 bbox-only,
            # 不让一次回溯失败把整路流崩掉。stgcn_verdict 留 None → cascade 当"未表态"。
            print(
                f"[FallCascade] PoseC3D classify_sequence failed, degrade to bbox-only: "
                f"{type(e).__name__}: {e}"
            )

    # ─── 运动学特征 ────────────────────────────────────
    @staticmethod
    def _bbox_h(b: tuple[float, ...]) -> float:
        return max(b[3] - b[1], 1.0)

    @staticmethod
    def _bbox_w(b: tuple[float, ...]) -> float:
        return max(b[2] - b[0], 1.0)

    def _update_kinematic_peaks(self, track: _BBoxTrack, bbox: tuple[float, ...]) -> None:
        """每帧调用，在最近 _KIN_WINDOW 窗口上算瞬时 vy_max 和 ar_flip，并累计到
        track 的生命周期峰值。

        这样即使 ALARM 比冲击晚 stillness_frames (~2s) 才触发，peak_vy 仍然记住冲击
        瞬间的大数值。bbox_history 必须已经追加当前 bbox。
        """
        history = list(track.bbox_history)
        if len(history) < 2:
            # 初始化 AR baseline 作为后续翻转比较基准（h/w，越大越"竖立"）
            ratio0 = self._bbox_h(bbox) / self._bbox_w(bbox)
            track.kin_ar_baseline = ratio0
            track.max_h_w_ratio = ratio0
            return
        # vy: 最后一对相邻帧的 bbox 底部 y 位移，归一化到当前 bbox 高度
        prev_bbox = history[-2][1]
        cur_bbox = history[-1][1]
        h_ref = max(self._bbox_h(prev_bbox), self._bbox_h(cur_bbox))
        vy = (cur_bbox[3] - prev_bbox[3]) / h_ref
        if vy > track.peak_vy:
            track.peak_vy = vy
        # ay: 二阶有限差分 (需要 3+ 帧 bbox 历史)
        if len(history) >= 3:
            y2 = history[-3][1][3]
            y1 = history[-2][1][3]
            y0 = history[-1][1][3]
            h_ay = max(self._bbox_h(history[-2][1]), self._bbox_h(history[-1][1]))
            ay = (y0 - 2 * y1 + y2) / h_ay
            if abs(ay) > abs(track.peak_ay):
                track.peak_ay = ay
        # ar_flip: baseline (track 起始 h/w) 到当前 h/w 的下降量
        cur_ar = self._bbox_h(cur_bbox) / self._bbox_w(cur_bbox)
        if cur_ar > track.max_h_w_ratio:
            track.max_h_w_ratio = cur_ar
        flip = track.kin_ar_baseline - cur_ar
        if flip > track.peak_ar_flip:
            track.peak_ar_flip = flip

    def _kinematic_signals(self, track: _BBoxTrack) -> dict:
        """ALARM 时读取 track 的运动学峰值判定是否有冲击。"""
        has_spike = track.peak_vy > self._kin_vy_thresh or track.peak_ar_flip > self._kin_ar_thresh
        slow_descent = (
            track.peak_ar_flip > self._kin_ar_thresh
            and track.peak_vy < self._kin_vy_thresh
            and abs(track.peak_ay) < self._kin_ay_thresh
        )
        return {
            "vy_max": float(track.peak_vy),
            "ar_flip": float(track.peak_ar_flip),
            "ay_max": float(track.peak_ay),
            "cy_drop": 0.0,
            "has_spike": bool(has_spike),
            "slow_descent": bool(slow_descent),
        }

    # ─── TTR 微动观察 ──────────────────────────────────
    def _update_ttr_micro(
        self,
        track: _BBoxTrack,
        frame: np.ndarray,
        bbox: tuple[float, ...],
    ) -> None:
        """TTR 观察期每帧: 提取末端关键点, 累积微动能量。"""
        kpts = self._pose_provider(frame, bbox)
        if kpts is None or kpts.shape != (17, 3):
            return
        end_kpts = kpts[_TTR_END_JOINTS, :2].astype(np.float32, copy=False)
        if track.ttr_last_kpts is not None:
            h = max(bbox[3] - bbox[1], 1.0)
            delta = np.linalg.norm(end_kpts - track.ttr_last_kpts, axis=1)
            track.ttr_micro_sum += float(np.mean(delta)) / h
            track.ttr_kpt_count += 1
        track.ttr_last_kpts = end_kpts.copy()

    # ─── 一次性视频处理 ─────────────────────────────────
    def process_video(
        self,
        video_path: str | Path,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[FallEvent]:
        """
        一次性处理整段视频，返回所有 FallEvent。

        注意：会先 `reset()` 本 cascade，清掉之前视频的 track/stgcn 状态 ——
        若要保留状态跨视频流式喂帧，请用 `update_frame` 并自管 frame_idx 单调递增。
        """
        import cv2

        self.reset()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        all_events: list[FallEvent] = []
        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                ts = frame_idx / fps
                events = self.update_frame(frame, frame_idx, ts)
                all_events.extend(events)
                if progress_cb is not None and frame_idx % 30 == 0:
                    progress_cb(frame_idx, total)
        finally:
            cap.release()

        return all_events
