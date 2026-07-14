"""`python -m falldown_cascade.ui` → 启动 Gradio。

支持 CLI 参数覆盖配置文件 (~/.falldown_cascade/config.yaml)：
  python -m falldown_cascade.ui                   # 默认 127.0.0.1:7860
  python -m falldown_cascade.ui --host 0.0.0.0    # 暴露给 Tailscale / 局域网
  python -m falldown_cascade.ui --port 8080
  python -m falldown_cascade.ui --config /path/to/config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from falldown_cascade.ui.app import launch
from falldown_cascade._console import enable_utf8_stdio


def main():
    enable_utf8_stdio()
    p = argparse.ArgumentParser(prog="python -m falldown_cascade.ui")
    p.add_argument(
        "--host",
        default=None,
        help="UI 监听 host (默认 127.0.0.1; 暴露给 Tailscale/局域网请用 0.0.0.0)",
    )
    p.add_argument("--port", type=int, default=None, help="UI 端口 (默认 7860)")
    p.add_argument("--share", action="store_true", help="Gradio share=True，启用临时公网穿透链接")
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="配置文件路径 (默认 ~/.falldown_cascade/config.yaml)",
    )
    args = p.parse_args()
    launch(server_name=args.host, server_port=args.port, share=args.share, config_path=args.config)


if __name__ == "__main__":
    main()
