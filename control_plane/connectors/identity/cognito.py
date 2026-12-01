"""Amazon Cognito: hosted-UI OAuth endpoints plus user-pool admin calls."""

from __future__ import annotations

import base64
import json
from functools import cached_property

import boto3
import httpx
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.connectors.identity.base import (
    IdentityConnector,
    IdentityUser,
    Tokens,
)

logger = get_logger(__name__)

_HTTP_TIMEOUT = httpx.Timeout(10.0)


def _user_from_attributes(attrs: dict, sub: str | None = None) -> IdentityUser:
    provider_user_id = attrs.get("custom:provider_user_id")
    return IdentityUser(
        sub=attrs.get("sub", sub or ""),
        email=attrs.get("email", ""),
        email_verified=str(attrs.get("email_verified", False)).lower() == "true",
        groups=attrs.get("custom:groups"),
        provider_user_id=provider_user_id.lower() if provider_user_id else None,
        role=attrs.get("custom:role"),
        tenant_id=attrs.get("custom:tenant_id"),
        app_access_status=attrs.get("custom:app_access_status"),
    )


class CognitoConnector(IdentityConnector):
    def __init__(self, http: httpx.AsyncClient | None = None) -> None:
        self._http = http or httpx.AsyncClient(timeout=_HTTP_TIMEOUT)
        settings = get_settings()
        self._cognito = settings.auth.cognito
        self._region = settings.aws.region
        domain = self._cognito.domain
        self.token_url = f"https://{domain}/oauth2/token"
        self.userinfo_url = f"https://{domain}/oauth2/userInfo"
        self.revoke_url = f"https://{domain}/oauth2/revoke"
        # Where the user pool's tokens come from and its signing keys live,
        # built as ``libs.commons.auth.bearer_auth`` builds them.
        self.issuer = (
            f"https://cognito-idp.{self._region}.amazonaws.com/"
            f"{self._cognito.user_pool_id}"
        )
        self.jwks_url = f"{self.issuer}/.well-known/jwks.json"

    @cached_property
    def _idp(self):
        """The cognito-idp client for user-pool admin calls."""
        return boto3.client("cognito-idp", region_name=self._region)

    def _auth_headers(self) -> dict[str, str]:
        secret = self._cognito.client_secret
        pair = (
            f"{self._cognito.client_id}:{secret.get_secret_value() if secret else ''}"
        )
        encoded = base64.b64encode(pair.encode()).decode()
        return {
            "Content-Type": "application/x-www-form-urlencoded",
            "Authorization": f"Basic {encoded}",
        }

    async def _token(self, data: dict, error: str) -> dict:
        data = {"client_id": self._cognito.client_id, **data}
        response = await self._http.post(
            self.token_url, headers=self._auth_headers(), data=data
        )
        if response.status_code != 200:
            raise Exception(f"{error}: {response.text}")
        return response.json()

    async def exchange_code(self, code: str, redirect_uri: str) -> Tokens:
        body = await self._token(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
            },
            "Token exchange failed",
        )
        return Tokens(
            access_token=body["access_token"],
            id_token=body["id_token"],
            refresh_token=body["refresh_token"],
            expires_in=body.get("expires_in", 3600),
        )

    async def refresh_tokens(self, refresh_token: str) -> Tokens:
        body = await self._token(
            {"grant_type": "refresh_token", "refresh_token": refresh_token},
            "Token refresh failed",
        )
        return Tokens(
            access_token=body["access_token"],
            id_token=body.get("id_token", ""),
            refresh_token=body.get("refresh_token", refresh_token),
            expires_in=body.get("expires_in", 3600),
        )

    async def get_user(self, access_token: str) -> IdentityUser:
        response = await self._http.get(
            self.userinfo_url, headers={"Authorization": f"Bearer {access_token}"}
        )
        if response.status_code != 200:
            raise Exception(f"Failed to get user: {response.text}")
        data = response.json()
        if "sub" not in data or "email" not in data:
            raise Exception("Failed to get user: userInfo lacks sub or email")
        return _user_from_attributes(data)

    async def signing_keys(self) -> dict[str, dict]:
        """The user pool's JWKS signing keys, by ``kid``.

        HTTP, network and JSON errors propagate (``httpx.HTTPStatusError``,
        ``httpx.RequestError``, ``json.JSONDecodeError``), as does a key
        without a ``kid`` (``KeyError``).
        """
        response = await self._http.get(self.jwks_url, timeout=10.0)
        response.raise_for_status()
        jwks = response.json()
        return {key["kid"]: key for key in jwks.get("keys", [])}

    async def revoke_token(self, refresh_token: str) -> bool:
        response = await self._http.post(
            self.revoke_url,
            headers=self._auth_headers(),
            data={"token": refresh_token, "client_id": self._cognito.client_id},
        )
        return response.status_code == 200

    def get_user_by_id(self, user_id: str) -> IdentityUser | None:
        """A user-pool user by ``sub``; None if missing or on error.

        Uses boto3 (sync) — wrap with ``asyncio.to_thread`` in async code.
        """
        try:
            response = self._idp.admin_get_user(
                UserPoolId=self._cognito.user_pool_id, Username=user_id
            )
        except self._idp.exceptions.UserNotFoundException:
            return None
        except Exception as e:
            logger.error("Error fetching user by ID %s: %s", user_id, e)
            return None
        attrs = {a["Name"]: a["Value"] for a in response.get("UserAttributes", [])}
        # A federated user's provider id is the first identity's userId; the
        # custom attribute is used only when that JSON cannot be read.
        provider_user_id = None
        if attrs.get("identities"):
            try:
                identities = json.loads(attrs["identities"])
                if identities:
                    provider_user_id = identities[0].get("userId")
            except (json.JSONDecodeError, KeyError, IndexError):
                provider_user_id = attrs.get("custom:provider_user_id")
        attrs["custom:provider_user_id"] = provider_user_id
        return _user_from_attributes(attrs, sub=user_id)

    def set_user_attributes(self, user_id: str, attributes: dict) -> bool:
        """Set custom attributes (``custom:`` prefix added); False on failure.

        None values are skipped. Uses boto3 (sync).
        """
        user_attributes = [
            {
                "Name": key if key.startswith("custom:") else f"custom:{key}",
                "Value": str(value),
            }
            for key, value in attributes.items()
            if value is not None
        ]
        if not user_attributes:
            return True
        try:
            self._idp.admin_update_user_attributes(
                UserPoolId=self._cognito.user_pool_id,
                Username=user_id,
                UserAttributes=user_attributes,
            )
            return True
        except self._idp.exceptions.UserNotFoundException:
            return False
        except Exception as e:
            logger.error("Error setting user attributes for %s: %s", user_id, e)
            return False
