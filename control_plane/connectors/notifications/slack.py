"""Slack incoming webhook: post one message.

One bounded POST, no retry. Rendering the message and deciding that a failure
must not affect the caller's outcome stay with the caller.
"""

from __future__ import annotations

import asyncio

import httpx

from control_plane.config import get_settings

DEFAULT_TIMEOUT_S = 2.0


def is_usable_webhook_url(url: str | None) -> bool:
    """A real webhook, not unset / blank / an infra placeholder."""
    return bool(url) and url.strip().lower().startswith("https://")


class SlackWebhook:
    def __init__(
        self,
        webhook_url: str | None = None,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        if webhook_url is None:
            secret = get_settings().notifications.slack_webhook_url
            webhook_url = secret.get_secret_value() if secret else None
        self._url = (webhook_url or "").strip() or None
        self._timeout_s = timeout_s
        self._http = http

    @property
    def configured(self) -> bool:
        return is_usable_webhook_url(self._url)

    async def post(self, message: dict) -> None:
        """Post ``message`` (Slack JSON); raises on no webhook, timeout or non-2xx."""
        if not self.configured:
            raise RuntimeError("Slack webhook not configured")
        # wait_for bounds an injected client too, not just httpx's own timeout.
        response = await asyncio.wait_for(self._send(message), timeout=self._timeout_s)
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"Slack webhook returned HTTP {response.status_code}")

    async def _send(self, message: dict) -> httpx.Response:
        kwargs = {
            "json": message,
            "headers": {"Content-Type": "application/json"},
            "timeout": self._timeout_s,
        }
        if self._http is not None:
            return await self._http.post(self._url, **kwargs)
        async with httpx.AsyncClient() as http:
            return await http.post(self._url, **kwargs)
