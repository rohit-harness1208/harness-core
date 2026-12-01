"""Generic HTTP proxy endpoint.

``POST /api/proxy`` accepts a JSON envelope describing a request to an
arbitrary target and returns the target's raw response (status, body bytes,
content-type) unwrapped.

Auth is a single control header ``X-Proxy-Api-Key`` compared constant-time
against the ``PROXY_API_KEY`` env var. Every header the target needs travels
in the envelope's ``headers`` field, never on the proxy request itself.
Forward-anywhere: there is no host allowlist.

Copied from ``proxy/routes/proxy.py`` (and ``proxy/models.py``; the 502
bodies from ``proxy/services/proxy_service.py``). Changes: mounted in the
``public`` group; the key check is auth's ``MachineAuthService
.verify_proxy_key`` (``PROXY_API_KEY`` read raw), awaited in the handler after
the envelope is validated, as before (422 before 503/401); the forwarding is
the ``HttpForwarder`` connector.
"""

import json
from typing import Annotated, Any, Optional, Union

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from pydantic import BaseModel, Field

from control_plane.auth.dependencies import get_machine_auth_service
from control_plane.auth.services.machine_auth import (
    PROXY_API_KEY_HEADER,
    MachineAuthService,
)
from control_plane.connectors.http import (
    HttpForwarder,
    ProxyValidationError,
    UpstreamFailed,
    UpstreamTimeout,
)

proxy_router = APIRouter(prefix="/proxy", tags=["proxy"])


class ProxyRequest(BaseModel):
    """JSON envelope describing a request to forward to an arbitrary target.

    Everything the target needs (its own ``authorization``, ``x-api-key``,
    ``content-type``, etc.) goes in ``headers`` so it never collides with the
    proxy's own control headers.
    """

    url: str = Field(..., description="Full target URL; must be http or https.")
    method: str = Field(
        ..., description="HTTP method (GET/POST/PUT/PATCH/DELETE/HEAD/OPTIONS)."
    )
    headers: Optional[dict[str, str]] = Field(
        None, description="Headers to send to the target."
    )
    body: Optional[Union[dict[str, Any], list[Any], str]] = Field(
        None,
        description=(
            "Request body. A JSON object/array is forwarded as a JSON body; "
            "a string is forwarded as the raw request body. Omit for no body."
        ),
    )
    timeout: Optional[float] = Field(
        None, description="Per-request timeout in seconds."
    )


def get_http_forwarder() -> HttpForwarder:
    return HttpForwarder()


def _error_body(error: str, detail: str) -> str:
    """Build a small JSON error payload as bytes-ready text."""
    return json.dumps({"error": error, "detail": detail})


@proxy_router.post("")
async def proxy(
    request: ProxyRequest,
    machine: Annotated[MachineAuthService, Depends(get_machine_auth_service)],
    forwarder: Annotated[HttpForwarder, Depends(get_http_forwarder)],
    x_proxy_api_key: Optional[str] = Header(None, alias=PROXY_API_KEY_HEADER),
) -> Response:
    """Forward the described request to its target and return the raw response."""
    # 503 unset / 401 wrong: an AuthError, rendered by the app's handler as
    # the old HTTPException.
    machine.verify_proxy_key(x_proxy_api_key)

    try:
        forwarded = await forwarder.forward(
            url=request.url,
            method=request.method,
            headers=request.headers,
            body=request.body,
            timeout=request.timeout,
        )
    except ProxyValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except UpstreamTimeout as exc:
        return Response(
            content=_error_body("Upstream request timed out", str(exc)),
            status_code=502,
            media_type="application/json",
        )
    except UpstreamFailed as exc:
        return Response(
            content=_error_body("Upstream request failed", str(exc)),
            status_code=502,
            media_type="application/json",
        )
    return Response(
        content=forwarded.content,
        status_code=forwarded.status_code,
        headers=forwarded.headers,
    )


__all__ = ["proxy_router"]
