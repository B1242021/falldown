"""把 stdout/stderr 的文本编码统一成 UTF-8（跨平台）。

Windows 控制台默认 cp936/GBK：直接 print 中文，重定向到文件/管道时落地的
是 GBK 字节，和 Linux/macOS（默认 UTF-8）不一致。在各应用入口 main() 开头
调用一次 enable_utf8_stdio()，让三端的程序输出一律是 UTF-8。

只在应用入口显式调用，不在 import 时副作用化全局 stdio —— 本包也可作为库被引用。
"""
from __future__ import annotations

import sys


def enable_utf8_stdio() -> None:
    """把 sys.stdout / sys.stderr 重新配置为 UTF-8（幂等；不支持或失败时静默跳过）。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:  # 被替换成了不支持 reconfigure 的对象
            continue
        try:
            reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass
