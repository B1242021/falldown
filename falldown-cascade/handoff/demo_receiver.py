#!/usr/bin/env python3
"""本地 Demo 接收端 —— 只印 JSON，驗證通報有沒有送到。

用途：
  現場 Demo / 自己測試 webhook。不是正式後台、不是照護 UI、不做 LLM。
  正式接收端請隊友依 HANDOFF.md 實作。

啟動：
  python handoff/demo_receiver.py
  # 預設 http://127.0.0.1:8787/api/alarm

可選：
  set FALLDOWN_WEBHOOK_SECRET=your-secret
  python handoff/demo_receiver.py --port 8787
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _out(text: str) -> None:
    """Windows cp950 console-safe print (prefer UTF-8 bytes when possible)."""
    data = (text if text.endswith("\n") else text + "\n").encode("utf-8", errors="replace")
    try:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    except Exception:
        sys.stdout.write(text.encode("ascii", errors="replace").decode("ascii") + "\n")
        sys.stdout.flush()


class AlarmHandler(BaseHTTPRequestHandler):
    secret: str = ""

    def log_message(self, fmt: str, *args) -> None:
        _out(f"[{_now()}] " + (fmt % args))

    def _send(self, code: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/health", "/api/health"):
            self._send(200, {"ok": True, "service": "falldown-demo-receiver", "path": "/api/alarm"})
            return
        self._send(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in ("/api/alarm", "/alarm"):
            self._send(404, {"ok": False, "error": "use POST /api/alarm"})
            return

        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"

        if self.secret:
            sig = self.headers.get("X-Falldown-Signature") or ""
            if not sig.startswith("sha256="):
                _out(f"\n[{_now()}] REJECT missing signature\n")
                self._send(401, {"ok": False, "error": "missing_signature"})
                return
            expected = hmac.new(self.secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()
            provided = sig.removeprefix("sha256=")
            if not hmac.compare_digest(expected, provided):
                _out(f"\n[{_now()}] REJECT bad HMAC signature\n")
                self._send(401, {"ok": False, "error": "bad_signature"})
                return

        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError as exc:
            _out(f"\n[{_now()}] REJECT invalid JSON: {exc}\n")
            self._send(400, {"ok": False, "error": "invalid_json"})
            return

        pretty = json.dumps(payload, ensure_ascii=False, indent=2)
        _out(f"\n{'=' * 60}")
        _out(f"[{_now()}] FALL ALARM received")
        _out("=" * 60)
        _out(pretty)
        _out("=" * 60 + "\n")

        try:
            if sys.platform == "win32":
                import winsound

                winsound.Beep(880, 350)
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
        except Exception:
            pass

        self._send(200, {"ok": True, "received": True, "event": payload.get("event")})


def main() -> None:
    parser = argparse.ArgumentParser(description="falldown-cascade local alarm receiver (demo only)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument(
        "--secret",
        default=os.environ.get("FALLDOWN_WEBHOOK_SECRET", ""),
        help="same as detector webhook.secret (optional)",
    )
    args = parser.parse_args()

    AlarmHandler.secret = args.secret or ""
    server = ThreadingHTTPServer((args.host, args.port), AlarmHandler)
    url = f"http://{args.host}:{args.port}/api/alarm"
    _out("falldown demo receiver (JSON verify only, NOT the caregiver UI)")
    _out(f"  POST URL : {url}")
    _out(f"  HMAC     : {'ON' if AlarmHandler.secret else 'OFF'}")
    _out("  Ctrl+C to stop\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _out("\nstopped")


if __name__ == "__main__":
    main()
