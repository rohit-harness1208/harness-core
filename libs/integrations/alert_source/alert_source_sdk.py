"""SDK for an external alert-source system (J&J's implementation is AIDA,
backed by their "Savant" API, https://dev.io.api.savant.clienta.com).

Extends HTTPHelper for retry/backoff. Auth is a single static per-tenant
`x-api-key` header — confirmed live against the real dev API (via its own
/openapi.json schema and direct curl testing): no OAuth2/token endpoint
exists, unlike CrmSDK's client-credentials flow. The list call also
requires a `group` query value (confirmed required — a request without it
422s); it's modeled here as a per-instance field.

Unlike CrmSDK, this class is named for the capability (alert source),
not the vendor — the REST contract below (endpoints, field names) is still
AIDA's real one; only the naming is generic.

Read-only: the decision-writeback endpoint (POST .../decision) and the
single-alert lookup used only by the old decision pre-flight/reconcile
checks were removed along with the decision feature.
"""

import json
import os
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlencode, urljoin

from libs.http_helper.http_helper import HTTPHelper
from libs.logging.logging import get_logger

logger = get_logger(__name__)


class AlertSourceSDK(HTTPHelper):
    """SDK for an external alert-source API (J&J's AIDA/Savant, today)."""

    def __init__(self, api_base_url: str, api_key: str, group: str):
        required = {
            "api_base_url": api_base_url,
            "api_key": api_key,
            "group": group,
        }
        missing = [k for k, v in required.items() if not v or not str(v).strip()]
        if missing:
            raise ValueError(
                f"Missing or empty required alert-source configuration fields: {', '.join(missing)}"
            )

        self.api_key = api_key
        self.group = group
        super().__init__(base_url=api_base_url, timeout=30)

    @staticmethod
    def _proxy_relay() -> Optional[Tuple[str, str]]:
        """Optional proxy relay (url, api_key) for environments without
        direct line-of-sight to AIDA/Savant (dev.io.api.savant.clienta.com and
        stg.io.api.savant.clienta.com are only reachable from inside J&J's
        network — local dev goes through the deployed Harness proxy
        instead). Mirrors CrmSDK's relay pattern exactly. Active only
        when both env vars are set, so it can never fire by accident in a
        deployed environment that already has direct network access."""
        url = os.getenv("ALERT_SOURCE_PROXY_URL")
        key = os.getenv("ALERT_SOURCE_PROXY_API_KEY")
        return (url, key) if url and key else None

    async def _make_request(
        self, method: str, endpoint: str, **kwargs
    ) -> Dict[str, Any]:
        """Route alert-source requests through the proxy relay when one is
        configured. With no relay configured (the default — every deployed
        environment sits inside J&J's network already) this is a straight
        pass-through to HTTPHelper._make_request."""
        relay = self._proxy_relay()
        if not relay:
            return await super()._make_request(method, endpoint, **kwargs)

        relay_url, relay_api_key = relay

        target_url = urljoin(self.base_url + "/", endpoint.lstrip("/"))
        params = kwargs.pop("params", None)
        if params:
            target_url = f"{target_url}?{urlencode(params)}"

        headers = self.get_default_headers()
        if kwargs.get("headers"):
            headers.update(kwargs.pop("headers"))

        json_data = kwargs.pop("json", None)
        data = kwargs.pop("data", None)
        body: Optional[str] = None
        if json_data is not None:
            body = json.dumps(json_data)
        elif isinstance(data, dict):
            body = urlencode(data)
        elif data is not None:
            body = data

        envelope = {
            "url": target_url,
            "method": method,
            "headers": headers,
            "body": body,
            "timeout": self.timeout.total,
        }

        logger.debug(
            f"Routing alert-source {method} request via proxy relay: {target_url}"
        )

        return await super()._make_request(
            "POST",
            relay_url,
            json=envelope,
            # Never auto-follow a Location off-proxy — a 3xx here is
            # unexpected and must surface as an error rather than a direct
            # (unwhitelisted, key-leaking) request from this host.
            allow_redirects=False,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "X-Proxy-Api-Key": relay_api_key,
            },
        )

    def get_default_headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-api-key": self.api_key,
        }

    async def get_pending_alerts(
        self,
        status: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        page: int = 1,
        limit: int = 20,
    ) -> Dict[str, Any]:
        """GET /api/core/v1/alerts — bulk pull, paginated. `group` is
        required on every call to this endpoint per AIDA's own OpenAPI
        schema.

        `status` is no longer part of AIDA's documented contract (confirmed
        live: sending status=pending vs. omitting it returns identical
        results — AIDA now server-side filters to business-approved alerts
        only). Kept as an optional passthrough rather than removed outright,
        in case it's ever reintroduced."""
        params: Dict[str, Any] = {
            "group": self.group,
            "page": page,
            "limit": limit,
        }
        if status:
            params["status"] = status
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        return await self.get("api/core/v1/alerts", params=params)


def get_alert_source_sdk(configuration: Dict[str, Any]) -> AlertSourceSDK:
    """Build an AlertSourceSDK from a tenant_settings configuration dict —
    mirrors get_crm_sdk()'s factory shape in crm_sdk.py."""
    return AlertSourceSDK(
        api_base_url=configuration["apiBaseUrl"],
        api_key=configuration["apiKey"],
        group=configuration["group"],
    )
