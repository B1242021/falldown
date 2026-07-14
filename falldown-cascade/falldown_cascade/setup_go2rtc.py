#!/usr/bin/env python3
"""确保本机有可用的 go2rtc 二进制; 没有就按 OS/架构从 GitHub releases 下载。

被 run.sh / run.bat 调用, 也可单独跑:
    python -m falldown_cascade.setup_go2rtc                  # 有就跳过, 没有就下载最新版
    python -m falldown_cascade.setup_go2rtc --force          # 强制重新下载
    python -m falldown_cascade.setup_go2rtc --version v1.9.14 # 指定版本 tag

下载目标: ~/.falldown_cascade/bin/go2rtc[.exe]
  —— 这个目录由 run.sh / run.bat 提前加进 PATH, 之后 shutil.which 以及代码里的
     Go2rtcManager (默认 binary="go2rtc", 走 PATH 查找) 都能找到它。

资源命名已对照 go2rtc v1.9.14 release 核实:
  Linux 是裸二进制 (go2rtc_linux_amd64 ...), mac/Windows 是 zip 包。

仅用 stdlib (urllib + zipfile), 不引入第三方依赖。
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import shutil
import stat
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from falldown_cascade._console import enable_utf8_stdio

REPO = "AlexxIT/go2rtc"
BIN_DIR = Path.home() / ".falldown_cascade" / "bin"  # 必须与 run.sh/run.bat 里加进 PATH 的目录一致
UA = {"User-Agent": "falldown-cascade-setup"}  # GitHub API 不带 UA 会 403


def _target_path() -> Path:
    name = "go2rtc.exe" if platform.system() == "Windows" else "go2rtc"
    return BIN_DIR / name


def _asset_name() -> str:
    """根据当前 OS + 架构选 go2rtc release 资源名。machine 统一小写后匹配。"""
    sysname = platform.system()
    machine = platform.machine().lower()

    if sysname == "Linux":
        table = {
            ("x86_64", "amd64"): "go2rtc_linux_amd64",
            ("aarch64", "arm64"): "go2rtc_linux_arm64",
            ("armv7l", "armv7"): "go2rtc_linux_arm",
            ("armv6l", "armv6"): "go2rtc_linux_armv6",
            ("i386", "i686", "x86"): "go2rtc_linux_i386",
        }
    elif sysname == "Darwin":
        table = {
            ("x86_64", "amd64"): "go2rtc_mac_amd64.zip",
            ("arm64", "aarch64"): "go2rtc_mac_arm64.zip",
        }
    elif sysname == "Windows":
        table = {
            ("amd64", "x86_64"): "go2rtc_win64.zip",
            ("arm64", "aarch64"): "go2rtc_win_arm64.zip",
            ("x86", "i386", "i686"): "go2rtc_win32.zip",
        }
    else:
        raise SystemExit(
            f"暂不支持的系统: {sysname}. "
            f"请手动从 https://github.com/{REPO}/releases 下载 go2rtc 放进 PATH。"
        )

    for keys, asset in table.items():
        if machine in keys:
            return asset
    raise SystemExit(
        f"无法为 {sysname}/{machine} 匹配 go2rtc 资源。"
        f"请手动从 https://github.com/{REPO}/releases 下载放进 PATH。"
    )


def _download_url(asset: str, version: str | None) -> str:
    """指定了版本就直接拼 URL; 否则查 latest release 取精确 download url。"""
    if version:
        return f"https://github.com/{REPO}/releases/download/{version}/{asset}"
    api = f"https://api.github.com/repos/{REPO}/releases/latest"
    req = urllib.request.Request(api, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(
            f"查询 go2rtc 最新版失败 (HTTP {e.code})。GitHub API 可能限流了, "
            f"可用 --version vX.Y.Z 指定版本绕开。"
        ) from e
    except urllib.error.URLError as e:
        raise SystemExit(
            f"连不上 GitHub API ({e.reason})。检查网络, 或用 --version 指定版本。"
        ) from e
    for a in data.get("assets", []):
        if a.get("name") == asset:
            return a["browser_download_url"]
    raise SystemExit(f"最新 release ({data.get('tag_name')}) 里找不到资源 {asset}。")


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.read()
    except urllib.error.URLError as e:  # HTTPError 是其子类, 一并兜住
        raise SystemExit(f"下载 go2rtc 失败: {getattr(e, 'reason', e)} ({url})") from e


def _extract_from_zip(blob: bytes, target: Path) -> None:
    """mac/win 的 zip 里只有一个 go2rtc 可执行文件, 抽出来写到 target。"""
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            member = next(
                (n for n in zf.namelist() if Path(n).name in ("go2rtc", "go2rtc.exe")),
                None,
            )
            if member is None:
                raise SystemExit(f"zip 里没找到 go2rtc 可执行文件: {zf.namelist()}")
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile as e:
        raise SystemExit(
            f"下载的 go2rtc zip 损坏/不完整 ({e})。重试, 或用 --version 指定其他版本。"
        ) from e


def main() -> int:
    enable_utf8_stdio()
    ap = argparse.ArgumentParser(description="确保 go2rtc 可用, 缺失则按平台下载")
    ap.add_argument("--force", action="store_true", help="即使已存在也重新下载")
    ap.add_argument(
        "--version",
        default=os.environ.get("GO2RTC_VERSION"),
        help="指定版本 tag (如 v1.9.14); 默认取最新 release",
    )
    args = ap.parse_args()

    if not args.force:
        # 系统已装 (在 PATH 上) 或本地缓存已下过 → 不动
        found = shutil.which("go2rtc")
        if found:
            print(f"go2rtc 已就绪 (PATH): {found}")
            return 0
        if _target_path().exists():
            print(f"go2rtc 已就绪 (本地缓存): {_target_path()}")
            return 0

    asset = _asset_name()
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    target = _target_path()

    url = _download_url(asset, args.version)
    print(f"未发现 go2rtc, 开始下载: {url}")
    blob = _fetch(url)

    if asset.endswith(".zip"):
        _extract_from_zip(blob, target)
    else:
        target.write_bytes(blob)

    if platform.system() != "Windows":
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(f"go2rtc 已就绪: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
