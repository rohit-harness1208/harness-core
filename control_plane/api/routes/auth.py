"""``/auth``: sign-in callback, logout, the current user and token refresh.

Copied from ``authentication.routes.auth``. The work is in auth's
``LoginService`` (callback, refresh, logout) and ``RedirectService`` (where
to send the browser, the cookies); these routes read the request, call them
and build the same responses: status codes, ``Location``, ``Set-Cookie``
(``harness_session``, same parameters and domains) and bodies.

Two routers, so ``api/app.py`` can mount each in its group:

- ``auth_public_router``: ``GET /callback`` and ``POST /logout`` (no user);
- ``auth_protected_router``: ``GET /me`` and ``POST /refresh``, both behind
  ``CurrentUser`` (``/refresh`` was not on the old ACL exclusion list, so it
  needed a signed-in user too).

As before (bugs kept): every error while completing the callback becomes a
500 ``"Authentication failed: <error>"`` (a 403 included); logout clears the
cookie only on the ``ALLOWED_ORIGINS`` root domains.
"""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse

from control_plane.api.dependencies import get_user_directory
from control_plane.api.schemas.auth import RefreshTokenRequest
from control_plane.auth import AuthError, LoginService, RedirectService, client_hints
from control_plane.auth.dependencies import (
    CurrentTenant,
    CurrentUser,
    cookie_scheme,
    get_login_service,
    get_redirect_service,
)
from control_plane.tenancy import UserAttributeSource

auth_public_router = APIRouter(prefix="/auth", tags=["auth"])
auth_protected_router = APIRouter(prefix="/auth", tags=["auth"])


def _http_error(e: AuthError) -> HTTPException:
    return HTTPException(status_code=e.status_code, detail=e.detail)


@auth_public_router.get("/callback")
async def callback(
    request: Request,
    login: Annotated[LoginService, Depends(get_login_service)],
    code: str = None,
    error: str = None,
    state: str = "/",
):
    """Handle OAuth callback"""
    hints = client_hints(
        request.headers, request.client.host if request.client else None
    )
    try:
        result = await login.complete_callback(code, error, state, client_hints=hints)
    except AuthError as e:
        raise _http_error(e) from e

    response = RedirectResponse(url=result.url)
    if result.cookie:
        # Set cookie with default TTL (10 days, matching session TTL)
        response.set_cookie(**result.cookie)
    return response


@auth_public_router.post("/logout")
async def logout(
    session_id: Annotated[str | None, Depends(cookie_scheme)],
    login: Annotated[LoginService, Depends(get_login_service)],
    redirects: Annotated[RedirectService, Depends(get_redirect_service)],
):
    """Logout user"""
    await login.logout_user(session_id)

    # Clear cookies for all domains
    response = JSONResponse(content={"message": "Logged out"})
    for params in redirects.logout_cookies():
        response.set_cookie(**params)

    return response


@auth_protected_router.get("/me")
async def get_user(
    user: CurrentUser,
    tenant: CurrentTenant,
    directory: Annotated[UserAttributeSource, Depends(get_user_directory)],
):
    """Get current user"""

    def parse_to_list(value):
        try:
            # Try parsing as JSON
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
            else:
                return [parsed]
        except (json.JSONDecodeError, TypeError):
            # If already a list or invalid JSON string
            return value if isinstance(value, list) else [value]

    persona = None
    sub_tas = []
    try:
        tenant_id = tenant.data_tenant
        provider_user_id = user.provider_user_id or user.email
        if tenant_id and provider_user_id:
            data = directory.get_user_data(tenant_id, provider_user_id) or {}
            persona = data.get("persona") or data.get("persona_code")
            sub_ta = data.get("sub_tas") or data.get("sub_ta")
            if isinstance(sub_ta, list):
                sub_tas = sub_ta
            elif sub_ta:
                sub_tas = [sub_ta]
    except Exception:
        pass

    return {
        "user": {
            "sub": user.sub,
            "email": user.email,
            "email_verified": user.email_verified,
            "groups": parse_to_list(user.groups),
            "provider_user_id": user.provider_user_id,
            "role": user.role,
            "tenant_id": user.tenant_id,
            "persona": persona,
            "sub_tas": sub_tas,
        }
    }


@auth_protected_router.post("/refresh")
async def refresh_token(
    request_body: RefreshTokenRequest,
    user: CurrentUser,
    login: Annotated[LoginService, Depends(get_login_service)],
):
    """Refresh access token using refresh token from request body"""
    try:
        return await login.refresh(request_body.refresh_token)
    except AuthError as e:
        raise _http_error(e) from e


__all__ = ["auth_protected_router", "auth_public_router"]
