"""The alert source socket: pull pending alerts from a client's own alert system.

A client with such a system writes the plug in its pack
(``clients/<x>/connectors/alerts/``). Transport only: mapping records to the
app's alert shape is the caller's job.

Where the system is not reachable directly (local dev), requests can go through
a proxy relay configured by ``ALERT_SOURCE_PROXY_URL`` /
``ALERT_SOURCE_PROXY_API_KEY``; with neither set requests go straight out.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlencode, urljoin

from libs.http_helper.http_helper import HTTPHelper
from libs.logging.logging import get_logger

from control_plane.config import get_settings

logger = get_logger(__name__)


@dataclass(frozen=True)
class PollPageResult:
    """One page of raw records from an alert source."""

    raw_records: tuple[dict[str, Any], ...]
    current_page: int
    total_pages: int
    max_source_created_at: datetime | None = None


class AlertSource(HTTPHelper, ABC):
    """One connection to a client's alert system, over HTTP."""

    @abstractmethod
    async def get_pending_alerts(
        self,
        page: int = 1,
        limit: int = 20,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> PollPageResult:
        """One page of pending alerts."""

    async def _make_request(self, method: str, endpoint: str, **kwargs) -> Any:
        alerts = get_settings().alerts
        if not (alerts.proxy_url and alerts.proxy_api_key):
            return await super()._make_request(method, endpoint, **kwargs)

        target_url = urljoin(self.base_url + "/", endpoint.lstrip("/"))
        params = kwargs.pop("params", None)
        if params:
            target_url = f"{target_url}?{urlencode(params)}"
        headers = self.get_default_headers()
        headers.update(kwargs.pop("headers", None) or {})
        json_data = kwargs.pop("json", None)
        data = kwargs.pop("data", None)
        if json_data is not None:
            body = json.dumps(json_data)
        elif isinstance(data, dict):
            body = urlencode(data)
        else:
            body = data
        logger.debug("Routing alert-source %s via proxy relay: %s", method, target_url)
        return await super()._make_request(
            "POST",
            alerts.proxy_url,
            json={
                "url": target_url,
                "method": method,
                "headers": headers,
                "body": body,
                "timeout": self.timeout.total,
            },
            # Never follow a redirect off the proxy: that would send the API
            # key directly from this host.
            allow_redirects=False,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "X-Proxy-Api-Key": alerts.proxy_api_key.get_secret_value(),
            },
        )
