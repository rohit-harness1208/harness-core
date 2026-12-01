"""SlackNotifier — CrmEvent -> Slack incoming webhook.

One inline ``httpx`` POST per event, bounded by ``timeout_s``: no queue, no
background task, no retry, no dedup. Every failure (no webhook, timeout,
non-2xx, network, rendering) is swallowed, logged and reported to Sentry — a
Slack problem can never change a CRM submit's outcome.

Copied from ``libs/crm_notifier/slack.py``. Changes: imports point at this
feature's copies (and connectors' recorded copies); nothing else changed.
"""

import asyncio
from typing import Any, Awaitable, Callable

import httpx
from libs.logging.logging import get_logger
from libs.sentry.capture import capture_exception

from control_plane.features.call_logging.services.crm_notifier.base import (
    DEFAULT_TIMEOUT_S,
    CrmNotifier,
)
from control_plane.features.call_logging.services.crm_notifier.event import CrmEvent
from control_plane.features.call_logging.services.crm_notifier.render import render

logger = get_logger(__name__)

# (url, *, json, headers, timeout) -> response with ``status_code``
PostFn = Callable[..., Awaitable[Any]]


def is_usable_webhook_url(url: str | None) -> bool:
    """A real webhook, not unset / blank / an infra placeholder such as the
    ``"not-provided"`` default the ECS task definitions inject."""
    return bool(url) and url.strip().lower().startswith("https://")


async def _httpx_post(url: str, *, json: dict, headers: dict, timeout: float):
    async with httpx.AsyncClient(timeout=timeout) as http:
        return await http.post(url, json=json, headers=headers)


class SlackNotifier(CrmNotifier):
    def __init__(
        self,
        webhook_url: str | None = None,
        *,
        environment: str | None = None,
        dashboard_url: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        post: PostFn | None = None,
    ):
        self._webhook_url = (webhook_url or "").strip() or None
        self._environment = environment or "unknown"
        self._dashboard_url = dashboard_url or None
        self._timeout_s = timeout_s
        self._post = post or _httpx_post

    async def notify(self, event: CrmEvent) -> None:
        if not is_usable_webhook_url(self._webhook_url):
            logger.debug("[crm_notifier] Slack webhook not configured; skipping")
            return
        try:
            message = render(event, self._environment, self._dashboard_url)
            # wait_for bounds an injected/misbehaving transport too, not just httpx.
            response = await asyncio.wait_for(
                self._post(
                    self._webhook_url,
                    json=message,
                    headers={"Content-Type": "application/json"},
                    timeout=self._timeout_s,
                ),
                timeout=self._timeout_s,
            )
            status = getattr(response, "status_code", None)
            if status is None or not 200 <= int(status) < 300:
                raise RuntimeError(f"Slack webhook returned HTTP {status}")
            logger.debug("[crm_notifier] Slack notification sent: %s", event.kind)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(
                "[crm_notifier] failed to send Slack notification %s: %r",
                event.kind,
                e,
            )
            try:
                capture_exception(
                    e,
                    tags={"component": "crm_slack_notifier", "event_kind": event.kind},
                    contexts={
                        "notification_data": {
                            "kind": event.kind,
                            "severity": str(event.severity),
                            "tenant": event.tenant,
                            "session_id": event.session_id,
                        }
                    },
                )
            except Exception:  # Sentry itself must not break the contract
                pass
