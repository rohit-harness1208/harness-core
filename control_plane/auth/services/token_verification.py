"""Check a bearer token's signature and claims against its identity provider.

Copied from ``libs.commons.auth.bearer_auth.verify_cognito_jwt``: RS256 with
the user pool's signing key, the pool as issuer, 10 seconds of clock leeway,
then ``token_use`` (``access`` or ``id``) and the app client (``client_id``
for access tokens, ``aud`` for id tokens). Rejections raise ``AuthError``s
with the old status codes and texts: ``NotAuthenticated`` (401) and
``SigningKeysUnavailable`` (500).

Azure AD tokens are NOT checked here yet: the old ``verify_aad_jwt`` is
waiting for a security fix on ``dev`` (plan step 6, "Azure token
verification (blocked)"). ``verify_aad_token`` raises
``AzureTokenVerificationPending`` until then.
"""

from __future__ import annotations

from typing import Any

import jwt
from libs.logging.logging import get_logger

from control_plane.auth.domain.errors import AuthError, NotAuthenticated
from control_plane.auth.services import jwks
from control_plane.config import get_settings
from control_plane.connectors.identity.cognito import CognitoConnector

logger = get_logger(__name__)


class AzureTokenVerificationPending(NotImplementedError):
    """Azure AD bearer tokens cannot be verified until plan step 6 lands.

    TODO(auth step 6, blocked): copy ``verify_aad_jwt`` from the fixed version
    on ``dev`` and remove this error.
    """


async def verify_cognito_token(
    token: str,
    cognito: CognitoConnector,
    require_access_token: bool = True,
) -> dict[str, Any]:
    """Verify a Cognito-issued JWT locally using JWKS."""
    app_client_id = get_settings().auth.cognito.client_id
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as e:
        logger.warning(f"Malformed token header: {e}")
        raise NotAuthenticated("Invalid token.")

    kid = header.get("kid")
    if not kid:
        raise NotAuthenticated("No key ID in token header")

    try:
        signing_key = await jwks.signing_key(jwks.COGNITO, cognito, kid)
    except AuthError:
        raise
    except Exception as e:
        logger.error(f"Key resolution error: {e}")
        raise NotAuthenticated("Unable to resolve signing key.")

    try:
        claims = jwt.decode(
            token,
            signing_key,
            algorithms=["RS256"],
            issuer=cognito.issuer,
            options={"verify_aud": False},
            leeway=10,
        )
    except jwt.ExpiredSignatureError:
        raise NotAuthenticated("Token expired.")
    except jwt.InvalidIssuerError:
        raise NotAuthenticated("Invalid token issuer.")
    except jwt.PyJWTError as e:
        logger.warning(f"JWT decode error: {e}")
        raise NotAuthenticated("Invalid token.")

    expected_use = "access" if require_access_token else "id"
    if claims.get("token_use") != expected_use:
        raise NotAuthenticated(f"Wrong token use: expected '{expected_use}'.")

    if expected_use == "access":
        if claims.get("client_id") != app_client_id:
            raise NotAuthenticated("Invalid client_id.")
    else:
        aud = claims.get("aud")
        if (isinstance(aud, str) and aud != app_client_id) or (
            isinstance(aud, list) and app_client_id not in aud
        ):
            raise NotAuthenticated("Invalid audience.")

    return claims


async def verify_aad_token(token: str) -> dict[str, Any]:
    """Not available yet; see ``AzureTokenVerificationPending``."""
    raise AzureTokenVerificationPending(
        "Azure AD token verification is blocked pending a security fix "
        "(auth plan step 6)"
    )
