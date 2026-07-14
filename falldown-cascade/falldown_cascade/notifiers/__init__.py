"""可选告警通知层。

Cascade 本身不发短信、不推消息 —— 它只在 `FallEvent.is_alarm = True` 时
把事件交给一个 `Notifier`（如果有的话）。

实现 `Notifier` Protocol 即可对接任意下游（自托管推送服务、Webhook、邮件……）。
默认提供 `WebhookNotifier`：POST 一段 JSON 到指定 URL，下游自己决定怎么响铃。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from falldown_cascade.notifiers.webhook import WebhookNotifier

if TYPE_CHECKING:
    from falldown_cascade.cascade import FallEvent


@runtime_checkable
class Notifier(Protocol):
    """Cascade 在每次 alarm 触发时调用一次 `notify(event)`。

    实现注意：
      - `notify` 在主流水线线程里被调用 —— 必须**非阻塞**或仅短暂阻塞，
        不要在里面同步等数百毫秒的网络请求。`WebhookNotifier` 用 daemon
        线程做 fire-and-forget 是参考实现。
      - 不要 raise。Cascade 会兜底 `try/except` 但抛异常会污染日志。
    """

    def notify(self, event: "FallEvent") -> None: ...


__all__ = ["Notifier", "WebhookNotifier"]
