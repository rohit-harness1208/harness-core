"""Forwarding one described request to an arbitrary target (the proxy route).

Copied from ``proxy/services/proxy_service.py``. Changes: no FastAPI here (a
connector): ``forward`` returns the target's ``Forwarded`` response (status,
headers without the hop-by-hop / encoding ones, body bytes) and raises
``UpstreamTimeout`` / ``UpstreamFailed`` where the old service built its 502
``Response`` (the route builds it, same body); the envelope is passed as its
fields; ``PROXY_TIMEOUT_SECONDS`` is Settings ``api.proxy_timeout_seconds``
(raw), parsed as before. Same validation, body split, redirects, logging.

Forward-anywhere: there is no host allowlist (copied as-is).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import httpx
from libs.logging.logging import get_logger

from control_plane.config import get_settings

logger = get_logger(__name__)

# Methods the proxy is willing to forward (upper-case, canonical form).
_ALLOWED_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}

# Fallback timeout when neither the envelope nor PROXY_TIMEOUT_SECONDS provides one.
_DEFAULT_TIMEOUT_SECONDS = 30.0

# Upstream response headers that must not be passed back verbatim: httpx has
# already decoded the body, so these hop-by-hop / encoding headers would be wrong.
_EXCLUDED_RESPONSE_HEADERS = {
    "content-encoding",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
}


class ProxyValidationError(Exception):
    """Raised when the request envelope is invalid (maps to a 400)."""


class UpstreamTimeout(Exception):
    """The target timed out (the route answers 502)."""


class UpstreamFailed(Exception):
    """The target could not be reached (the route answers 502)."""


@dataclass(frozen=True)
class Forwarded:
    """The target's final response, as the route hands it back."""

    status_code: int
    content: bytes
    headers: dict[str, str] = field(default_factory=dict)


class HttpForwarder:
    @staticmethod
    def _resolve_timeout(requested: Optional[float]) -> float:
        """Resolve the per-request timeout: envelope value, else env, else default."""
        if requested is not None:
            return float(requested)
        env_value = get_settings().api.proxy_timeout_seconds
        if env_value:
            try:
                return float(env_value)
            except ValueError:
                logger.warning(
                    "Invalid PROXY_TIMEOUT_SECONDS=%r; using default %ss",
                    env_value,
                    _DEFAULT_TIMEOUT_SECONDS,
                )
        return _DEFAULT_TIMEOUT_SECONDS

    @staticmethod
    def _validate(method: Optional[str], url: Optional[str]) -> str:
        """Validate the envelope and return the canonical (upper-case) method."""
        canonical = (method or "").strip().upper()
        if canonical not in _ALLOWED_METHODS:
            raise ProxyValidationError(
                f"Unsupported method '{method}'. Allowed: "
                f"{', '.join(sorted(_ALLOWED_METHODS))}."
            )
        target = (url or "").strip()
        if not (target.startswith("http://") or target.startswith("https://")):
            raise ProxyValidationError(
                "url must be an absolute http:// or https:// URL."
            )
        return canonical

    async def forward(
        self,
        *,
        url: str,
        method: str,
        headers: Optional[dict[str, str]] = None,
        body: Optional[Union[dict[str, Any], list[Any], str]] = None,
        timeout: Optional[float] = None,
    ) -> Forwarded:
        """Forward the envelope to its target and return its response.

        Raises :class:`ProxyValidationError` (400) for a bad envelope and
        ``UpstreamTimeout`` / ``UpstreamFailed`` (502) on upstream
        connection/timeout failures (the original error is the ``__cause__``).
        """
        method = HttpForwarder._validate(method, url)
        resolved_timeout = HttpForwarder._resolve_timeout(timeout)

        # Split body between httpx json= and content=:
        #   - dict/list with no caller content-type -> json= (httpx sets the header)
        #   - dict/list with a caller content-type   -> serialize ourselves and send
        #     via content= so httpx doesn't override the caller's content-type
        #   - str -> content= as-is
        json_body: Optional[Union[dict[str, Any], list[Any]]] = None
        content_body: Optional[Union[str, bytes]] = None
        caller_set_content_type = any(
            key.lower() == "content-type" for key in (headers or {})
        )
        if isinstance(body, (dict, list)):
            if caller_set_content_type:
                content_body = json.dumps(body).encode()
            else:
                json_body = body
        elif isinstance(body, str):
            content_body = body

        try:
            # follow_redirects=True: any 3xx is chased here, from this host's
            # whitelisted egress IP, so callers never see a Location header
            # they might follow directly (off-proxy) themselves.
            async with httpx.AsyncClient(
                timeout=resolved_timeout, follow_redirects=True
            ) as client:
                upstream = await client.request(
                    method,
                    url,
                    headers=headers or None,
                    json=json_body,
                    content=content_body,
                )
        except httpx.TimeoutException as exc:
            logger.warning("Proxy upstream timeout for %s %s: %s", method, url, exc)
            raise UpstreamTimeout(str(exc)) from exc
        except httpx.HTTPError as exc:
            logger.warning(
                "Proxy upstream connection error for %s %s: %s",
                method,
                url,
                exc,
            )
            raise UpstreamFailed(str(exc)) from exc

        # The target's final response verbatim: same status, same body bytes,
        # and all upstream headers (content-type included; redirects were
        # already followed above so no 3xx Location reaches the caller) except
        # the hop-by-hop / encoding headers that would be wrong now that httpx
        # has decoded the body.
        return Forwarded(
            status_code=upstream.status_code,
            content=upstream.content,
            headers={
                key: value
                for key, value in upstream.headers.items()
                if key.lower() not in _EXCLUDED_RESPONSE_HEADERS
            },
        )


__all__ = [
    "Forwarded",
    "HttpForwarder",
    "ProxyValidationError",
    "UpstreamFailed",
    "UpstreamTimeout",
]
