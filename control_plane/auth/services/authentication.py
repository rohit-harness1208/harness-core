"""Who is calling: the session cookie first, then a bearer token.

Copied from ``libs.commons.auth.dependencies`` (``get_session``,
``get_current_user``), ``libs.commons.auth.sessions``
(``_recover_session_from_refresh_token``) and
``libs.commons.auth.bearer_auth`` (``get_user_from_bearer_token``). Takes the
cookie value and ``Authorization`` header as plain strings; the web layer
reads them from the request.

As before:

- a session missing from Redis is recovered from its refresh token, and that
  recovery ALWAYS asks Cognito, whichever provider the user signed in with
  (bug C, kept); a failed recovery forgets the refresh token;
- bearer tokens are told apart by issuer; any error gives ``None``.

Azure AD bearer tokens give ``None`` until their verification lands
(``token_verification.AzureTokenVerificationPending``).

The one addition: once a user is resolved, their tenant is compared with the
deployment's data tenant (``tenancy.ensure_token_tenant``). It only logs, and
never changes the answer.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

from libs.logging.logging import get_logger

from control_plane.auth.domain.session import Session
from control_plane.auth.domain.tokens import bearer_token, is_aad_token
from control_plane.auth.domain.user import User
from control_plane.auth.repositories.session_store import SessionStore
from control_plane.auth.repositories.users import UserRepository
from control_plane.auth.services.provisioning import ProvisioningService
from control_plane.auth.services.token_verification import (
    verify_aad_token,
    verify_cognito_token,
)
from control_plane.connectors.identity.base import IdentityUser
from control_plane.connectors.identity.cognito import CognitoConnector
from control_plane.database import engine
from control_plane.tenancy import ensure_token_tenant

logger = get_logger(__name__)


def user_from_identity(identity: IdentityUser) -> User:
    return User(
        sub=identity.sub,
        email=identity.email,
        email_verified=identity.email_verified,
        groups=identity.groups,
        provider_user_id=identity.provider_user_id,
        role=identity.role,
        tenant_id=identity.tenant_id,
        app_access_status=identity.app_access_status,
    )


class AuthenticationService:
    def __init__(
        self,
        sessions: SessionStore,
        cognito: CognitoConnector,
        provisioning: ProvisioningService | None = None,
        *,
        transaction: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> None:
        self.sessions = sessions
        self.cognito = cognito
        self.provisioning = provisioning or ProvisioningService()
        self._transaction = transaction or engine.transaction

    # ---------- cookie ----------

    async def get_session(self, session_id: str | None) -> Session | None:
        """The session for a cookie value; a missing one is recovered if possible.

        Session validity is governed by the Redis TTL (10 days).
        """
        if not session_id:
            return None

        session = await self.sessions.get(session_id, recover=self.recover_session)
        if not session or session.is_expired():
            if session:
                await self.sessions.delete(session_id)
            return None

        return session

    async def recover_session(self, session_id: str) -> Session | None:
        """Attempt to recover session using stored refresh token"""
        try:
            refresh_token = await self.sessions.get_refresh_token(session_id)
            if not refresh_token:
                return None

            new_tokens = await self.cognito.refresh_tokens(refresh_token)
            user = user_from_identity(
                await self.cognito.get_user(new_tokens.access_token)
            )

            try:
                if user.provider_user_id:
                    # Sync database read inside async code, as before.
                    with self._transaction() as db:
                        acl_entry = UserRepository(db).get_by_provider_user_id(
                            user.provider_user_id
                        )
                    if acl_entry:
                        user.id = str(acl_entry["id"])
            except Exception as e:
                logger.warning(
                    f"Failed to populate user.id during session recovery: {e}"
                )

            # Recreate session with same session_id
            return await self.sessions.recreate(session_id, user, new_tokens)

        except Exception as e:
            logger.warning(
                f"Failed to recover session {session_id}... from refresh token: {e}"
            )
            await self.sessions.discard_refresh_token(session_id)
            return None

    # ---------- bearer ----------

    async def get_user_from_bearer_token(
        self, authorization: str | None
    ) -> User | None:
        """Get user from Bearer token -- auto-detects Cognito vs AAD by issuer."""
        access_token = bearer_token(authorization)
        if not access_token:
            return None

        try:
            if is_aad_token(access_token):
                # TODO(auth step 6, blocked): verify, then
                # ``provisioning.user_from_aad_claims(access_token, claims)``.
                await verify_aad_token(access_token)
                return None
            claims = await verify_cognito_token(
                access_token, self.cognito, require_access_token=True
            )
            return await self.provisioning.user_from_cognito_claims(claims)
        except Exception as e:
            logger.warning(f"Bearer token validation failed: {e}")
            return None

    # ---------- either ----------

    async def get_current_user(
        self, session_id: str | None, authorization: str | None
    ) -> User | None:
        """The session's user, else the bearer token's; ``None`` if neither."""
        session = await self.get_session(session_id)
        if session:
            user = session.user
        else:
            user = await self.get_user_from_bearer_token(authorization)
        if user:
            _check_tenant(user)
        return user


def _check_tenant(user: User) -> None:
    """Log a user whose tenant is not the deployment's data tenant; never raises."""
    try:
        ensure_token_tenant(user.tenant_id)
    except Exception as e:
        logger.warning(f"Token tenant check skipped: {e}")
