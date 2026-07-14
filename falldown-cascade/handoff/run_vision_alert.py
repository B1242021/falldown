#!/usr/bin/env python3
"""視覺組主流程：跌倒偵測 → 立刻 POST JSON 通報。

這是你的負責範圍實作入口（不含照護 UI / LLM）。

用法：
  # 1) 另開視窗先啟動接收端
  python handoff/demo_receiver.py

  # 2) 攝像頭即時偵測 + 通報
  python handoff/run_vision_alert.py --source 0

  # 3) 用測試影片
  python handoff/run_vision_alert.py --source path\\to\\fall.mp4 --no-preview

也可讀 handoff/settings.env（由 settings.example.env 複製）。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def main() -> int:
    _load_dotenv(Path(__file__).with_name("settings.env"))
    _load_dotenv(Path(__file__).with_name("settings.example.env"))

    p = argparse.ArgumentParser(description="Vision team: detect fall -> POST JSON alarm")
    p.add_argument(
        "--source",
        default=os.environ.get("SOURCE", "0"),
        help="0 / video path / rtsp URL",
    )
    p.add_argument(
        "--webhook-url",
        default=os.environ.get("WEBHOOK_URL", "http://127.0.0.1:8787/api/alarm"),
    )
    p.add_argument("--webhook-secret", default=os.environ.get("WEBHOOK_SECRET", ""))
    p.add_argument("--elder-id", default=os.environ.get("ELDER_ID", "sim_elder_01"))
    p.add_argument("--camera-id", default=os.environ.get("CAMERA_ID", "living_room"))
    p.add_argument("--no-stgcn", action="store_true", help="faster bbox-only mode")
    p.add_argument(
        "--max-side",
        type=int,
        default=1280,
        help="phone 4K portrait: shrink long side before detect (0=off)",
    )
    p.add_argument(
        "--no-preview",
        action="store_true",
        help="no OpenCV window (for video batch / headless)",
    )
    args = p.parse_args()

    # Reuse project CLI implementations
    from falldown_cascade.cli import cmd_detect, cmd_stream

    webhook_url = args.webhook_url
    common = argparse.Namespace(
        model="falldown.pt",
        pose_model="yolo26n-pose.pt",
        bbox_conf=0.25,
        streak=5,
        stillness=25,
        motion=0.10,
        no_stgcn=args.no_stgcn,
        webhook_url=webhook_url,
        webhook_secret=args.webhook_secret or "",
        elder_id=args.elder_id,
        camera_id=args.camera_id,
    )

    src = args.source
    # Digit camera / URL / stream → stream command; local video file → detect
    is_camera = src.isdigit()
    is_url = "://" in src
    path = Path(src)
    if is_camera or is_url:
        stream_args = argparse.Namespace(
            **vars(common),
            source=src,
            use_walltime=True,
        )
        print("=== Vision Alert (live stream) ===")
        print(f"source={src!r}")
        print(f"webhook={webhook_url}")
        print(f"elder_id={args.elder_id} camera_id={args.camera_id}")
        if args.no_preview:
            print("NOTE: --no-preview ignored for live stream (window still used).")
        return cmd_stream(stream_args)

    if not path.exists():
        print(f"source not found: {src}")
        return 1

    detect_args = argparse.Namespace(
        **vars(common),
        video=path,
        output=None,
        no_write=args.no_preview,
        max_side=args.max_side,
        auto_stillness=True,
    )
    print("=== Vision Alert (video file) ===")
    print(f"video={path}")
    print(f"webhook={webhook_url}")
    print(f"elder_id={args.elder_id} camera_id={args.camera_id}")
    print(f"max_side={args.max_side}")
    return cmd_detect(detect_args)


if __name__ == "__main__":
    raise SystemExit(main())
