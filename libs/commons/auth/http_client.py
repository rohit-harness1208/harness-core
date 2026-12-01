"""Shared async HTTP client for the auth module.

All auth submodules (cognito, aad, bearer_auth) that need to make external
HTTP calls should import `get_http_client()` from here instead of creating
their own clients.  This gives us a single connection-pooled client with
consistent timeout settings.
"""

from typing import Optional

import httpx

_HTTP_TIMEOUT = httpx.Timeout(10.0)
_http_client: Optional[httpx.AsyncClient] = None


def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(timeout=_HTTP_TIMEOUT)
    return _http_client
