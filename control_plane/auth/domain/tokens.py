"""Pure token helpers: no signature checks, no network.

Copied from ``libs.commons.auth.bearer_auth`` (bearer header, issuer peek,
Cognito claims to ``User``), ``libs.commons.auth.aad`` (unverified payload)
and ``authentication.routes.auth`` (``parse_state``). Signature checks against
the providers' signing keys are in ``services/token_verification.py``.
"""

from __future__ import annotations

import base64
import json
from typing import Any
from urllib.parse import unquote

from control_plane.auth.domain.user import User


def bearer_token(authorization: str | None) -> str | None:
    """The token in an ``Authorization: Bearer <token>`` header value."""
    if not authorization or not authorization.startswith("Bearer "):
        return None
    return authorization[7:]


def unverified_claims(token: str) -> dict[str, Any]:
    """The JWT payload, decoded without verification. Raises on a malformed token."""
    payload = token.split(".")[1]
    payload += "=" * (4 - len(payload) % 4)
    return json.loads(base64.urlsafe_b64decode(payload))


def peek_issuer(token: str) -> str:
    """Decode JWT payload (no verification) to read the `iss` claim."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (4 - len(payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
        return claims.get("iss", "")
    except Exception:
        return ""


def is_aad_issuer(iss: str) -> bool:
    return iss.startswith("https://login.microsoftonline.com") or iss.startswith(
        "https://sts.windows.net"
    )


def is_aad_token(token: str) -> bool:
    return is_aad_issuer(peek_issuer(token))


def user_from_cognito_claims(claims: dict[str, Any]) -> User:
    """The ``User`` a verified Cognito access token describes.

    Missing role, tenant or status are filled from the users table by the
    caller, as before.
    """
    return User(
        sub=claims.get("sub"),
        email=claims.get("email", ""),
        email_verified=claims.get("email_verified", "false"),
        groups=",".join(claims.get("cognito:groups", [])),
        provider_user_id=claims.get("custom:provider_user_id")
        or claims.get("provider_user_id", ""),
        role=claims.get("custom:role") or claims.get("role"),
        tenant_id=claims.get("custom:tenant_id") or claims.get("tenant_id"),
        app_access_status=claims.get("custom:app_access_status")
        or claims.get("app_access_status"),
    )


def parse_state(state: str) -> dict:
    """Parse the JSON state parameter.  Returns dict with 'redirect_url' and 'provider'."""
    result = {"redirect_url": "", "provider": "cognito"}
    if not state:
        return result
    try:
        state_obj = json.loads(unquote(state))
        if isinstance(state_obj, dict):
            result["redirect_url"] = state_obj.get("redirect_url", "")
            result["provider"] = state_obj.get("provider", "cognito")
        else:
            result["redirect_url"] = unquote(state)
    except (json.JSONDecodeError, TypeError):
        result["redirect_url"] = unquote(state)
    return result
