"""多路监控 YAML 配置加载。

配置文件默认位置：~/.falldown_cascade/config.yaml
不存在时返回空配置（UI 启动后用户也可手动新增流，但首版只支持配置文件）。
"""

from __future__ import annotations

import os
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_CONFIG_DIR = Path.home() / ".falldown_cascade"
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "config.yaml"

# 串行化所有配置写入: UI 多个 handler (加/删摄像头/改性能/webhook/目录) 都走
# load→改→save, 并发会互相覆盖。配合原子写 (临时文件 + os.replace) 防写一半损坏。
_SAVE_LOCK = threading.Lock()


@dataclass
class StreamConfig:
    name: str
    source: str | int  # RTSP URL / USB index / "/dev/videoN" / 本地文件路径 (检测用)
    enable_detection: bool = True
    # 预览 URL 由 go2rtc client 按 sanitize(name) 动态算, 不存到 yaml.


@dataclass
class PerformanceConfig:
    infer_every_n_frames: int = 1  # 1 = 每帧推理；提高可省 GPU（如 6 = 30fps 流推 5fps）。UI 不暴露
    bbox_conf: float = 0.25
    bbox_streak: int = 5
    stillness_frames: int = 25
    motion_threshold: float = 0.10
    enable_posec3d: bool = True
    falldown_class_id: int = 0  # 0=falldown
    alarm_cooldown_seconds: float = 10.0  # 同一 track 告警冷却 (秒). 防重复刷屏


@dataclass
class UIConfig:
    host: str = "127.0.0.1"  # 暴露给 Tailscale / 局域网请改 0.0.0.0
    port: int = 7860
    layout_rows: int = 3
    layout_cols: int = 3  # 网格上限 = rows × cols，最多 9
    refresh_interval: float = 1.0  # 每路预览刷新间隔（秒）
    output_dir: str = ""  # 多路告警截图/短片保存根目录;空=默认 ~/.cache/falldown_cascade/outputs/multistream


@dataclass
class Go2rtcConfig:
    """go2rtc 集成配置 (预览走 WebRTC 转流)。

    Args:
        host: API 主机, 默认 127.0.0.1
        api_port: REST API 端口, 默认 1984
        rtsp_port: go2rtc 转发的 RTSP 服务端口, 默认 8554 (检测如经 go2rtc 可用)
        binary: go2rtc 二进制路径 / 命令名, 默认 "go2rtc" (走 PATH 找)
        auto_start: 端口未占时是否自动 spawn 子进程, 默认 True;
            False = 仅检测共用, 找不到就报错
    """

    host: str = "127.0.0.1"
    api_port: int = 1984
    rtsp_port: int = 8554
    binary: str = "go2rtc"
    auto_start: bool = True


@dataclass
class WebhookConfig:
    """告警 Webhook 配置 (默认关, UI 上启用并填 URL 后生效)。

    Args:
        enabled: 是否启用 (默认 False, 避免新用户 URL 没填就乱发)
        url: 接收端完整 URL, 仅 http(s). 例: https://nas.tail-xxx.ts.net/api/alarm
        secret: 可选 HMAC-SHA256 共享密钥;非空时请求头加 X-Falldown-Signature
    """

    enabled: bool = False
    url: str = ""
    secret: str = ""


@dataclass
class AppConfig:
    streams: list[StreamConfig] = field(default_factory=list)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    webhook: WebhookConfig = field(default_factory=WebhookConfig)
    go2rtc: Go2rtcConfig = field(default_factory=Go2rtcConfig)


def load_config(path: Path | None = None) -> AppConfig:
    """读 YAML 配置。

    路径解析规则：
      - path=None: 用默认路径 ~/.falldown_cascade/config.yaml；不存在 → 返回空 AppConfig
      - path 显式传入但不存在 → FileNotFoundError (避免用户拼错路径静默 fallback)
    """
    explicit = path is not None
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        if explicit:
            raise FileNotFoundError(f"配置文件不存在: {path}")
        return AppConfig()
    try:
        import yaml
    except ImportError as e:
        raise RuntimeError(
            "多路监控配置需要 pyyaml。请安装：pip install 'falldown-cascade[ui]' "
            "或 pip install pyyaml"
        ) from e
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def _filter(cls, d: dict) -> dict:
        """只保留 dataclass 已定义的字段, 静默丢弃旧版本残留 / 未来字段。"""
        from dataclasses import fields
        known = {f.name for f in fields(cls)}
        return {k: v for k, v in (d or {}).items() if k in known}

    try:
        return AppConfig(
            streams=[StreamConfig(**_filter(StreamConfig, s)) for s in (data.get("streams") or [])],
            performance=PerformanceConfig(**_filter(PerformanceConfig, data.get("performance"))),
            ui=UIConfig(**_filter(UIConfig, data.get("ui"))),
            webhook=WebhookConfig(**_filter(WebhookConfig, data.get("webhook"))),
            go2rtc=Go2rtcConfig(**_filter(Go2rtcConfig, data.get("go2rtc"))),
        )
    except (TypeError, ValueError) as e:
        raise ValueError(f"配置文件格式错误 ({path}): {e}") from e


def save_config(cfg: AppConfig, path: Path | None = None) -> Path:
    """把 AppConfig 写回 YAML, UI 运行时新增/删除摄像头时调用。

    保持字段顺序 streams → performance → ui, 输出 UTF-8 + 中文不转义,
    便于用户事后手工编辑。
    """
    try:
        import yaml
    except ImportError as e:
        raise RuntimeError(
            "写配置需要 pyyaml: pip install 'falldown-cascade[ui]' 或 pip install pyyaml"
        ) from e
    from dataclasses import asdict

    path = Path(path) if path else DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "streams": [asdict(s) for s in cfg.streams],
        "performance": asdict(cfg.performance),
        "ui": asdict(cfg.ui),
        "webhook": asdict(cfg.webhook),
        "go2rtc": asdict(cfg.go2rtc),
    }
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    # 原子写: 同目录临时文件写满 → os.replace 原子换名。崩在写一半也不会
    # 损坏既有 config; _SAVE_LOCK 串行化并发 handler, 避免互相覆盖。
    with _SAVE_LOCK:
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".config-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    return path


def write_default_config(path: Path | None = None, overwrite: bool = False) -> Path:
    """写一份带注释的示例配置到默认位置。已存在且 overwrite=False 不动。"""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if path.exists() and not overwrite:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_DEFAULT_YAML, encoding="utf-8")
    return path


_DEFAULT_YAML = """# falldown-cascade 多路监控配置
# 改完保存后重启 UI 生效。

streams:
  # 取消注释、按实际情况修改：
  # - name: living-room
  #   source: rtsp://user:password@192.168.1.10:554/Streaming/Channels/101
  # - name: 前台
  #   source: 0   # USB 摄像头索引（Linux 也可写 /dev/video0）
  # - name: 测试
  #   source: /path/to/test.mp4   # 本地文件循环（演示用）

performance:
  infer_every_n_frames: 1     # 抽帧推理，越大越省算力（如 6 = 30fps 流只推 5fps）
  bbox_conf: 0.25             # YOLO bbox 置信度阈值
  bbox_streak: 5              # 连续 N 帧命中才算稳定
  stillness_frames: 25        # 静止 N 帧（≈1s @25fps）确认跌倒
  motion_threshold: 0.10
  enable_posec3d: true        # PoseC3D FP 过滤（关闭可减负，但 FP 会增加）
  falldown_class_id: 0
  alarm_cooldown_seconds: 10.0

ui:
  host: 127.0.0.1             # 暴露给 Tailscale / 局域网请改 0.0.0.0
  port: 7860
  layout_rows: 3              # 网格行
  layout_cols: 3              # 网格列；rows × cols 即上限路数，最多 9
  refresh_interval: 1.0       # 每路画面刷新间隔（秒）
  output_dir: ""              # 空=默认 ~/.cache/falldown_cascade/outputs/multistream

webhook:
  enabled: false
  url: ""
  secret: ""

go2rtc:
  host: 127.0.0.1
  api_port: 1984
  rtsp_port: 8554
  binary: go2rtc
  auto_start: true
"""
