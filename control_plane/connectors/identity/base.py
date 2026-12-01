"""The identity socket: OAuth code exchange, refresh and user info."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Tokens:
    access_token: str
    id_token: str
    refresh_token: str
    expires_in: int = 3600  # seconds; the providers' default access-token life


@dataclass(frozen=True)
class IdentityUser:
    """The user as the identity provider describes them.

    Attributes a provider does not supply are None.
    """

    sub: str
    email: str
    email_verified: bool = False
    groups: str | None = None
    provider_user_id: str | None = None
    role: str | None = None
    tenant_id: str | None = None
    app_access_status: str | None = None
    # The provider's own object id, where it differs from ``sub`` (Azure AD oid).
    object_id: str | None = None


class IdentityConnector(ABC):
    """An OAuth/OIDC identity provider (Cognito, Azure AD, ...)."""

    @abstractmethod
    async def exchange_code(self, code: str, redirect_uri: str) -> Tokens:
        """Exchange an authorization code for tokens."""

    @abstractmethod
    async def refresh_tokens(self, refresh_token: str) -> Tokens:
        """New tokens from a refresh token."""

    @abstractmethod
    async def get_user(self, access_token: str) -> IdentityUser:
        """The user an access token belongs to."""
