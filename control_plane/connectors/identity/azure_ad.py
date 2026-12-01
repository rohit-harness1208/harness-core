"""Microsoft Entra ID (Azure AD): OAuth2/OIDC tokens plus Microsoft Graph."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable

import httpx
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.connectors.identity.base import (
    IdentityConnector,
    IdentityUser,
    Tokens,
)

logger = get_logger(__name__)

GRAPH_SCOPE = "User.Read.All Group.Read.All offline_access"
GRAPH_URL = "https://graph.microsoft.com/v1.0"
_HTTP_TIMEOUT = httpx.Timeout(10.0)

# Told about each token request once it is answered: (response or None if it
# was never received, the error or None, the tokens or None). Used by the
# temporary token-exchange audit; it must not raise.
TokenResponseHook = Callable[
    [httpx.Response | None, BaseException | None, Tokens | None], None
]


def _claims(access_token: str) -> dict:
    """The (unverified) claims of a JWT; the token came straight from AAD."""
    payload = access_token.split(".")[1]
    payload += "=" * (4 - len(payload) % 4)
    return json.loads(base64.urlsafe_b64decode(payload))


class AzureAdConnector(IdentityConnector):
    """Azure AD sign-in.

    ``username_domain`` (e.g. ``"@corp.example.com"``) is stripped from the
    ``unique_name`` claim to form ``provider_user_id``, for orgs whose CRM user
    ids are the bare account name.
    """

    def __init__(
        self,
        username_domain: str | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self._http = http or httpx.AsyncClient(timeout=_HTTP_TIMEOUT)
        self._username_domain = (username_domain or "").lower() or None
        self._aad = get_settings().auth.aad
        tenant_id = self._aad.tenant_id
        base = f"https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0"
        self.token_url = f"{base}/token"
        self.authorize_url = f"{base}/authorize"
        # As ``libs.commons.auth.bearer_auth`` builds it: an unset tenant id
        # gives an empty path segment there, so it does here.
        self.jwks_url = (
            f"https://login.microsoftonline.com/{tenant_id or ''}/discovery/v2.0/keys"
        )

    async def _post_token(
        self,
        data: dict[str, str],
        error: str,
        default_refresh_token: str = "",
        *,
        headers: dict[str, str] | None = None,
        on_response: TokenResponseHook | None = None,
    ) -> Tokens:
        secret = self._aad.client_secret
        data = {
            "client_id": self._aad.client_id,
            "client_secret": secret.get_secret_value() if secret else "",
            "scope": GRAPH_SCOPE,
            **data,
        }
        response = None
        try:
            response = await self._http.post(self.token_url, data=data, headers=headers)
            if response.status_code != 200:
                logger.error("%s: %s", error, response.text)
                raise Exception(f"{error}: {response.text}")
            body = response.json()
            tokens = Tokens(
                access_token=body["access_token"],
                id_token=body.get("id_token", ""),
                refresh_token=body.get("refresh_token", default_refresh_token),
                expires_in=body.get("expires_in", 3600),
            )
        except Exception as exc:
            if on_response:
                on_response(response, exc, None)
            raise
        if on_response:
            on_response(response, None, tokens)
        return tokens

    async def exchange_code(
        self,
        code: str,
        redirect_uri: str,
        *,
        headers: dict[str, str] | None = None,
        on_response: TokenResponseHook | None = None,
    ) -> Tokens:
        """Exchange an authorization code for tokens.

        ``headers`` are added to the token request; ``on_response`` is told
        how it went (see ``TokenResponseHook``).
        """
        return await self._post_token(
            {
                "code": code,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
            "AAD token exchange failed",
            headers=headers,
            on_response=on_response,
        )

    async def refresh_tokens(self, refresh_token: str) -> Tokens:
        return await self._post_token(
            {"refresh_token": refresh_token, "grant_type": "refresh_token"},
            "AAD token refresh failed",
            default_refresh_token=refresh_token,
        )

    async def get_user(self, access_token: str) -> IdentityUser:
        """The user from the token claims, with the email from Graph /me if it answers."""
        claims = _claims(access_token)
        graph_email = None
        try:
            response = await self._http.get(
                f"{GRAPH_URL}/me", headers={"Authorization": f"Bearer {access_token}"}
            )
            if response.status_code == 200:
                me = response.json()
                graph_email = me.get("mail") or me.get("userPrincipalName")
        except Exception as exc:
            logger.warning(
                "Graph /me call failed, falling back to token claims: %s", exc
            )
        return IdentityUser(
            sub=claims.get("sub", ""),
            email=graph_email
            or claims.get("preferred_username")
            or claims.get("upn", ""),
            email_verified=True,
            provider_user_id=self.normalize_username(claims.get("unique_name", "")),
            object_id=claims.get("oid", ""),
        )

    def normalize_username(self, username: str) -> str:
        if not username:
            return username
        username = username.lower()
        domain = self._username_domain
        if domain and username.endswith(domain):
            return username[: -len(domain)]
        return username

    async def signing_keys(self) -> dict[str, dict]:
        """The tenant's JWKS signing keys, by ``kid``.

        Errors propagate as in ``CognitoConnector.signing_keys``.
        """
        response = await self._http.get(self.jwks_url, timeout=10.0)
        response.raise_for_status()
        jwks = response.json()
        return {key["kid"]: key for key in jwks.get("keys", [])}

    async def check_member_groups(
        self, access_token: str, user_oid: str, group_ids: list[str]
    ) -> list[str]:
        """The subset of ``group_ids`` the user belongs to ([] on error)."""
        response = await self._http.post(
            f"{GRAPH_URL}/users/{user_oid}/checkMemberGroups",
            headers={"Authorization": f"Bearer {access_token}"},
            json={"groupIds": group_ids},
        )
        if response.status_code != 200:
            logger.error(
                "checkMemberGroups failed (%s): %s",
                response.status_code,
                response.text[:500],
            )
            return []
        return response.json().get("value", [])
