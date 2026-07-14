#!/usr/bin/env python3
"""不開攝像頭，直接送一筆假 fall_alarm，確認通報通路。"""

from __future__ import annotations

import argparse
import os
import sys
import time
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
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def main() -> int:
    _load_dotenv(Path(__file__).with_name("settings.env"))
    p = argparse.ArgumentParser()
    p.add_argument(
        "--webhook-url",
        default=os.environ.get("WEBHOOK_URL", "http://127.0.0.1:8787/api/alarm"),
    )
    p.add_argument("--webhook-secret", default=os.environ.get("WEBHOOK_SECRET", ""))
    p.add_argument("--elder-id", default=os.environ.get("ELDER_ID", "sim_elder_01"))
    p.add_argument("--camera-id", default=os.environ.get("CAMERA_ID", "living_room"))
    args = p.parse_args()

    from falldown_cascade.cascade import FallEvent
    from falldown_cascade.notifiers import WebhookNotifier

    notifier = WebhookNotifier(
        url=args.webhook_url,
        secret=args.webhook_secret or None,
        extra_fields={"elder_id": args.elder_id, "camera_id": args.camera_id},
    )
    fake = FallEvent(
        frame_idx=1,
        timestamp=0.0,
        bbox=(100.0, 120.0, 300.0, 480.0),
        bbox_confidence=0.91,
        bbox_streak=5,
        stillness_frames=25,
        is_alarm=True,
        track_id=1,
        track_alarmed=True,
        stgcn_action="Fall Down",
        stgcn_confidence=0.9,
        stgcn_fall_prob=0.88,
        stgcn_downgraded=False,
    )
    print(f"POST test alarm -> {args.webhook_url}")
    notifier.notify(fake)
    time.sleep(1.0)  # wait daemon thread
    print("sent (check receiver terminal)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
