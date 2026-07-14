"""HTTP Webhook 通知器 —— 把跌倒告警 POST 给下游服务。

典型场景：与自托管 Server（如 Switchboard / Home Assistant / ntfy 自部署
实例）配合，由 Server 再 fan-out 给手机 PWA（Web Push）/ WebSocket 客户端 /
邮件 / 钉钉 等。

设计要点：
  - 仅依赖 `urllib`（标准库），不引入 requests
  - **后台 daemon 线程** 发请求，主流水线线程从不被网络阻塞
  - 可选 HMAC-SHA256 签名，下游用同一 secret 验签即可
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from falldown_cascade.cascade import FallEvent

logger = logging.getLogger(__name__)

_USER_AGENT = "falldown-cascade-webhook/0.1"


class WebhookNotifier:
    """把每次告警 POST 成 JSON 到 ``url``。

    Args:
        url: 接收端完整 URL，如 ``https://nas.tail-xxx.ts.net/api/alarm``。
            仅接受 http(s)。
        secret: 可选 HMAC-SHA256 共享密钥。设置后会在请求头加
            ``X-Falldown-Signature: sha256=<hex>``，下游可校验。
        timeout: 单次请求超时（秒，默认 5）。
        source: 写入 payload 的 ``source`` 字段，便于下游区分多个发送方。
        extra_fields: 可选额外字段（如 elder_id / camera_id），合并进 JSON；
            不覆盖核心视觉栏位。默认会补 ``detected_at`` (UTC ISO8601)。

    Payload schema::

        {
          "event": "fall_alarm",
          "timestamp": <float, 视频时间秒>,
          "frame_idx": <int>,
          "track_id": <int>,
          "bbox": [x1, y1, x2, y2],
          "bbox_confidence": <float>,
          "stgcn_action": <str|null>,
          "stgcn_fall_prob": <float>,
          "source": "falldown-cascade/0.1.0",
          "detected_at": "<ISO8601>",
          // + extra_fields...
        }
    """

    _CORE_KEYS = frozenset(
        {
            "event",
            "timestamp",
            "frame_idx",
            "track_id",
            "bbox",
            "bbox_confidence",
            "stgcn_action",
            "stgcn_fall_prob",
            "source",
        }
    )

    def __init__(
        self,
        url: str,
        secret: str | None = None,
        timeout: float = 5.0,
        source: str | None = None,
        extra_fields: Mapping[str, Any] | None = None,
        include_detected_at: bool = True,
    ) -> None:
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"WebhookNotifier requires http(s) URL, got: {url!r}")
        self.url = url
        self.timeout = timeout
        if source is None:
            # 延迟 import 避免 notifiers 子包加载时的循环依赖
            from falldown_cascade import __version__

            source = f"falldown-cascade/{__version__}"
        self.source = source
        self._secret = secret.encode("utf-8") if secret else None
        self._extra = dict(extra_fields or {})
        conflict = self._CORE_KEYS.intersection(self._extra)
        if conflict:
            raise ValueError(f"extra_fields must not override core keys: {sorted(conflict)}")
        self._include_detected_at = include_detected_at
        self._pending: list[threading.Thread] = []

    def notify(self, event: "FallEvent") -> None:
        payload = self._build_payload(event)
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers = {"Content-Type": "application/json", "User-Agent": _USER_AGENT}
        if self._secret is not None:
            sig = hmac.new(self._secret, body, hashlib.sha256).hexdigest()
            headers["X-Falldown-Signature"] = f"sha256={sig}"
        logger.info(
            "Webhook POST %s event=%s track=%s conf=%.2f",
            self.url,
            payload.get("event"),
            payload.get("track_id"),
            float(payload.get("bbox_confidence") or 0.0),
        )
        thread = threading.Thread(
            target=self._post,
            args=(body, headers),
            daemon=True,
            name="falldown-webhook",
        )
        thread.start()
        self._pending.append(thread)

    def flush(self, timeout: float = 8.0) -> bool:
        """Wait for in-flight webhook POSTs (call before CLI exit). Returns all OK."""
        if not self._pending:
            return True
        ok = True
        for t in self._pending:
            t.join(timeout=timeout)
            if t.is_alive():
                print(f"[webhook] WARN still sending to {self.url} (timeout {timeout}s)")
                ok = False
        self._pending.clear()
        return ok

    def _build_payload(self, event: "FallEvent") -> dict:
        payload: dict[str, Any] = {
            "event": "fall_alarm",
            "timestamp": float(event.timestamp),
            "frame_idx": int(event.frame_idx),
            "track_id": int(event.track_id),
            "bbox": [float(v) for v in event.bbox],
            "bbox_confidence": float(event.bbox_confidence),
            "stgcn_action": event.stgcn_action,
            "stgcn_fall_prob": float(event.stgcn_fall_prob),
            "source": self.source,
        }
        if self._include_detected_at and "detected_at" not in self._extra:
            payload["detected_at"] = datetime.now(timezone.utc).isoformat()
        if self._extra:
            payload.update(self._extra)
        return payload

    def _post(self, body: bytes, headers: dict[str, str]) -> None:
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                if resp.status >= 400:
                    print(f"[webhook] FAILED {self.url} HTTP {resp.status}")
                    logger.warning("Webhook %s returned HTTP %d", self.url, resp.status)
                else:
                    print(f"[webhook] OK sent to {self.url} (HTTP {resp.status})")
                    logger.info("Webhook OK %s HTTP %d", self.url, resp.status)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[webhook] FAILED {self.url} -> {exc}")
            logger.warning("Webhook %s failed: %s", self.url, exc)
