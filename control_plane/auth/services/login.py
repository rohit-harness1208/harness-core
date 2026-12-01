"""Signing in and out: login options, the OAuth callback, refresh and logout.

Copied from ``tenant.services.tenant_service`` (``/tenant/details``: login
options and authorize URLs), ``authentication.services.auth.AuthService``
(the callback per provider, logout, ``get_user_session``) and
``authentication.routes.auth`` (the ``/auth/callback`` checks and error
wrapping, ``/auth/refresh``). No routes: the web layer passes plain values in
and turns the answers (and ``AuthError``s) into responses.

Login domains are the ``login`` sections of every client's config.yaml plus
``domain/internal_login_domains.yaml``; each signs in with its identity
connector (the client's ``connectors.identity``, or the internal file's
``identity`` map), as the old ``auth_broker``.

Users-table work goes through ``ProvisioningService`` (its ``AclService`` and
write helpers, one async transaction each) and ``update_on_login`` in its own
sync ``transaction()``: one transaction per old repository call, as before.

Copied as they are (bugs kept, see the auth plan):

- bug B: an Azure user auto-provisioned on first login gets a session with
  role ``"user"`` and status ``"unclaimed"`` (the row created is right);
- bug C: logout revokes the refresh token with Cognito whatever the provider
  (errors ignored), and may first recover a missing session through Cognito;
- refresh is Cognito only;
- a login re-activates a revoked user (``update_status(..., "active")``);
- every error while completing the callback becomes a 500 whose detail is
  ``"Authentication failed: <error>"`` (a 403 included).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import yaml
from libs.logging.logging import get_logger

from control_plane.auth.domain.errors import (
    AccessDenied,
    AuthError,
    LoginFailed,
    TokenRefreshFailed,
)
from control_plane.auth.domain.login import (
    InternalLoginDomains,
    LoginOptions,
    SsoOption,
)
from control_plane.auth.domain.session import Session
from control_plane.auth.domain.tokens import parse_state
from control_plane.auth.repositories.persona_cache import PersonaCacheRepository
from control_plane.auth.repositories.session_store import SessionStore
from control_plane.auth.repositories.users import UserRepository
from control_plane.auth.services.aad_token_audit import AadTokenAudit
from control_plane.auth.services.authentication import (
    AuthenticationService,
    user_from_identity,
)
from control_plane.auth.services.group_roles import GroupRoleService
from control_plane.auth.services.provisioning import ProvisioningService
from control_plane.auth.services.redirects import (
    LoginRedirect,
    RedirectService,
    callback_url,
)
from control_plane.config import get_settings
from control_plane.connectors.identity.azure_ad import AzureAdConnector
from control_plane.connectors.identity.cognito import CognitoConnector
from control_plane.database import engine
from control_plane.tenancy.domain.client_config import LoginDomain
from control_plane.tenancy.services.client_config import (
    client_names,
    load_client_config,
)

logger = get_logger(__name__)

INTERNAL_LOGIN_DOMAINS_FILE = (
    Path(__file__).resolve().parents[1] / "domain" / "internal_login_domains.yaml"
)
AAD = "aad"


@cache
def internal_login_domains() -> InternalLoginDomains:
    """``domain/internal_login_domains.yaml``, read once per process."""
    data = yaml.safe_load(INTERNAL_LOGIN_DOMAINS_FILE.read_text(encoding="utf-8"))
    return InternalLoginDomains.model_validate(data)


def login_domains() -> list[tuple[LoginDomain, str]]:
    """Every login domain with its identity connector name: internal, then clients."""
    internal = internal_login_domains()
    rows = [(d, internal.identity[d.domain]) for d in internal.login.domains]
    for name in client_names():
        config = load_client_config(name)
        rows += [(d, config.connectors.identity) for d in config.login.domains]
    return rows


def client_hints(headers: Mapping[str, str], client_host: str | None) -> dict:
    """User agent + client IP for the (temporary) AAD token exchange audit.

    ``headers`` are the request headers (case-insensitive lookups, as the
    web framework's), ``client_host`` the peer address if known.
    """
    forwarded_for = headers.get("x-forwarded-for", "")
    return {
        "user_agent": headers.get("user-agent"),
        "client_ip": forwarded_for.split(",")[0].strip() or client_host,
    }


def _old_error_text(e: Exception) -> str:
    """``str(e)`` as the old route saw it: HTTP errors read ``"<status>: <detail>"``."""
    if isinstance(e, AuthError):
        return f"{e.status_code}: {e.detail}"
    return str(e)


class LoginService:
    def __init__(
        self,
        *,
        sessions: SessionStore,
        cognito: CognitoConnector,
        azure: AzureAdConnector,
        authentication: AuthenticationService,
        provisioning: ProvisioningService,
        group_roles: GroupRoleService,
        persona_cache: PersonaCacheRepository,
        redirects: RedirectService | None = None,
        aad_audit: AadTokenAudit | None = None,
        transaction: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> None:
        self.sessions = sessions
        self.cognito = cognito
        self.azure = azure
        self.authentication = authentication
        self.provisioning = provisioning
        self.acl = provisioning.acl
        self.group_roles = group_roles
        self.persona_cache = persona_cache
        self.redirects = redirects or RedirectService()
        self._transaction = transaction or engine.transaction
        self.aad_audit = aad_audit or AadTokenAudit(transaction=self._transaction)

    # ---------- login options (/tenant/details) ----------

    @staticmethod
    def extract_domain_from_email(email: str) -> str:
        """Extract domain from email address"""
        if "@" not in email:
            raise ValueError("Invalid email format")

        return email.split("@")[1].lower()

    @staticmethod
    def get_login_domain(domain: str) -> tuple[LoginDomain, str] | None:
        """The login domain (and its identity connector name), or None."""
        domain = domain.lower()
        for login_domain, identity in login_domains():
            if login_domain.domain == domain:
                return login_domain, identity
        return None

    @classmethod
    def get_login_options(
        cls, email: str, request_url: str | None = None
    ) -> LoginOptions | None:
        """The sign-in options for an email, with each SSO button's URL."""
        try:
            domain = cls.extract_domain_from_email(email)
            found = cls.get_login_domain(domain)

            if not found or not found[0].enabled:
                return None
            login_domain, identity = found

            settings = get_settings()
            use_aad = identity == AAD

            default_sso = None
            updated_sso_providers = []

            for configured in login_domain.sso_providers:
                provider = configured.resolved(
                    settings.auth.oidc_provider_name,
                    settings.deployment.api_domain_name,
                )
                if provider.enabled:
                    if use_aad:
                        auth_url = cls.build_aad_authorize_url(email, request_url)
                    else:
                        auth_url = cls.generate_auth_url_with_email_hint(
                            f"https://{settings.auth.cognito.domain}/oauth2/authorize",
                            email,
                            provider.idp,
                            request_url,
                        )

                    if domain == "Acme.com" and not use_aad:
                        auth_url = f"{provider.redirect_url}/?email={email}"

                    updated_provider = SsoOption(
                        name=provider.name,
                        type=provider.type,
                        redirect_url=auth_url,
                        display_name=provider.display_name,
                        enabled=provider.enabled,
                        idp=provider.idp,
                    )
                    updated_sso_providers.append(updated_provider)

                    if default_sso is None:
                        default_sso = updated_provider
                else:
                    updated_sso_providers.append(SsoOption(**provider.model_dump()))

            return LoginOptions(
                tenant_id=login_domain.login_tenant_id,
                domain=login_domain.domain,
                name=login_domain.name,
                sso_providers=updated_sso_providers,
                email_password_config=login_domain.email_password,
                default_sso_provider=default_sso,
            )

        except ValueError:
            return None

    @staticmethod
    def generate_auth_url_with_email_hint(
        base_url: str, email: str, idp: str, request_url: str | None = None
    ) -> str:
        """Generate Cognito auth URL with email as login hint"""
        # Get the OAuth callback URL (where OAuth provider sends the code)
        redirect_uri = callback_url(request_url)

        # Use original request_url as the frontend redirect (where user goes after auth)
        state_obj = {}
        if request_url:
            state_obj["redirect_url"] = request_url

        params = {
            "client_id": get_settings().auth.cognito.client_id,
            "response_type": "code",
            "scope": "email openid profile",
            "redirect_uri": redirect_uri,
            "state": json.dumps(state_obj),
            "identity_provider": idp,
        }
        return f"{base_url}?{urlencode(params)}"

    @staticmethod
    def build_aad_authorize_url(email: str, request_url: str | None = None) -> str:
        """Build Microsoft Entra ID (AAD) authorization URL"""
        aad = get_settings().auth.aad
        aad_tenant_id = aad.tenant_id
        aad_client_id = aad.client_id

        # Get the OAuth callback URL (where OAuth provider sends the code)
        redirect_uri = callback_url(request_url)

        # Use original request_url as the frontend redirect (where user goes after auth)
        state_obj = {"provider": "aad"}
        if request_url:
            state_obj["redirect_url"] = request_url

        params = {
            "client_id": aad_client_id,
            "response_type": "code",
            "redirect_uri": redirect_uri,
            "scope": "User.Read.All",
            "response_mode": "query",
            "state": json.dumps(state_obj),
            "login_hint": email,
        }
        base = (
            f"https://login.microsoftonline.com/{aad_tenant_id}/oauth2/v2.0/authorize"
        )
        return f"{base}?{urlencode(params)}&openExternal=true"

    # ---------- callback (/auth/callback) ----------

    async def complete_callback(
        self,
        code: str | None,
        error: str | None,
        state: str = "/",
        client_hints: dict | None = None,
    ) -> LoginRedirect:
        """The whole ``/auth/callback``: sign in, then where to redirect.

        Raises ``LoginFailed`` (400 or 500), as the route answered.
        """
        if error:
            logger.error("Cognito callback error: %s", error)
            raise LoginFailed(f"Authentication failed: {error}", status_code=400)

        if not code:
            logger.error("Cognito callback code not provided")
            raise LoginFailed("No authorization code", status_code=400)

        try:
            parsed = parse_state(state)
            request_url = parsed["redirect_url"]
            provider = parsed["provider"]
            result = await self.handle_callback(
                code, request_url, provider=provider, client_hints=client_hints
            )
            return self.redirects.after_login(
                state, request_url, result["session"], result["tokens"]
            )
        except Exception as e:
            raise LoginFailed(f"Authentication failed: {_old_error_text(e)}") from e

    async def handle_callback(
        self,
        code: str,
        request_url: str,
        provider: str = "cognito",
        client_hints: dict | None = None,
    ) -> dict:
        """Handle OAuth callback and create session.

        Args:
            provider: 'cognito' or 'aad'
            client_hints: ``client_hints(...)`` of the request (Azure only)

        Returns ``{"session": Session, "tokens": Tokens}``.
        """
        callback_uri = callback_url(request_url)

        if provider == "aad":
            return await self._handle_aad_callback(code, callback_uri, client_hints)
        return await self._handle_cognito_callback(code, callback_uri)

    async def _write_cognito_attributes(
        self,
        user_sub: str,
        attributes: dict,
        *,
        provider_user_id: str | None = None,
        email: str | None = None,
    ) -> bool:
        try:
            writeback_ok = await asyncio.to_thread(
                self.cognito.set_user_attributes, user_sub, attributes
            )
        except Exception:
            logger.exception(
                "Cognito writeback raised for sub=%s provider_user_id=%s email=%s attribute_keys=%s",
                user_sub,
                provider_user_id or "-",
                email or "-",
                ",".join(sorted(attributes)),
            )
            return False

        if not writeback_ok:
            logger.error(
                "Cognito writeback failed for sub=%s provider_user_id=%s email=%s attribute_keys=%s",
                user_sub,
                provider_user_id or "-",
                email or "-",
                ",".join(sorted(attributes)),
            )
        return bool(writeback_ok)

    @staticmethod
    def _apply_acl_to_user(
        user,
        acl_entry,
        *,
        provider_user_id: str | None = None,
    ) -> None:
        user.role = acl_entry.role
        user.tenant_id = acl_entry.tenant_name
        user.app_access_status = acl_entry.app_access_status
        user.provider_user_id = (
            provider_user_id or acl_entry.provider_user_id or user.provider_user_id
        )
        user.id = str(acl_entry.id)

    def _update_on_login(self, **values: Any) -> bool:
        """``update_on_login`` in its own transaction (sync, as before)."""
        with self._transaction() as session:
            return UserRepository(session).update_on_login(**values)

    async def _handle_cognito_callback(self, code: str, callback_uri: str) -> dict:
        tokens = await self.cognito.exchange_code(code, callback_uri)
        user = user_from_identity(await self.cognito.get_user(tokens.access_token))

        acl_entry = None
        if user.provider_user_id:
            logger.info(
                f"Looking up ACL entry by provider_user_id: {user.provider_user_id}"
            )
            acl_entry = await self.acl.get_acl_entry_by_provider_user_id(
                user.provider_user_id
            )
        else:
            logger.warning(
                f"User {user.email} has no provider_user_id, cannot lookup ACL entry"
            )

        if acl_entry:
            if acl_entry.app_access_status == "invited":
                acl_entry.app_access_status = "active"
            attributes = {
                "role": acl_entry.role,
                "tenant_id": acl_entry.tenant_name,
                "app_access_status": acl_entry.app_access_status,
            }
            provider_id = acl_entry.provider_user_id or user.provider_user_id
            if provider_id:
                provider_id = provider_id.lower()
                attributes["provider_user_id"] = provider_id

            await self._write_cognito_attributes(
                user.sub,
                attributes,
                provider_user_id=provider_id,
                email=user.email or None,
            )
            await self.acl.update_status(acl_entry.id, "active")
            self._update_on_login(
                user_id=acl_entry.id,
                app_access_status=acl_entry.app_access_status,
                provider_user_id=provider_id or None,
                auth_broker_provider="cognito",
                auth_broker_sub=user.sub,
                email_id=user.email or None,
            )
            self._apply_acl_to_user(
                user,
                acl_entry,
                provider_user_id=provider_id,
            )

            try:
                if acl_entry.persona:
                    await self.persona_cache.ensure_cache_fresh(
                        acl_entry.tenant_name, acl_entry.persona
                    )
            except Exception as e:
                logger.warning(f"Failed to refresh persona cache on login: {e}")
        else:
            logger.warning(
                f"No ACL entry found for provider_user_id: {user.provider_user_id}, "
                f"email: {user.email}, setting default role"
            )
            await self._write_cognito_attributes(
                user.sub,
                {"role": "user", "app_access_status": "unclaimed"},
                provider_user_id=user.provider_user_id or None,
                email=user.email or None,
            )
            user.role = "user"
            user.app_access_status = "unclaimed"

        session = await self.sessions.create(user, tokens)
        return {"session": session, "tokens": tokens}

    async def _handle_aad_callback(
        self, code: str, callback_uri: str, client_hints: dict | None = None
    ) -> dict:
        """AAD path: exchange code, resolve role from AD groups, auto-provision or update."""
        tenant_name = get_settings().deployment.tenant_name
        # TEMPORARY: the token exchange is audited (services/aad_token_audit.py).
        headers, on_response = self.aad_audit.code_exchange_hooks(
            callback_uri, **(client_hints or {})
        )
        tokens = await self.azure.exchange_code(
            code, callback_uri, headers=headers, on_response=on_response
        )
        identity = await self.azure.get_user(tokens.access_token)
        user, oid = user_from_identity(identity), identity.object_id

        (
            resolved_role,
            group_gating_active,
        ) = await self.group_roles.resolve_role_from_groups(tokens.access_token, oid)

        if group_gating_active and resolved_role is None:
            acl_entry = await self.acl.get_acl_entry_by_sub(user.sub)
            if not acl_entry and user.email:
                acl_entry = await self.acl.get_acl_entry_by_email(user.email)
            if acl_entry:
                logger.info(
                    f"[AAD] User {user.email} not in any mapped group -- "
                    f"deactivating (lazy revocation)"
                )
                await self.provisioning.deactivate_user(acl_entry.id)
            raise AccessDenied("User is not a member of any authorized AD group.")

        if group_gating_active and resolved_role is not None:
            acl_entry = await self.acl.get_acl_entry_by_sub(user.sub)
            if not acl_entry and user.email:
                acl_entry = await self.acl.get_acl_entry_by_email(user.email)

            if acl_entry:
                if acl_entry.role != resolved_role:
                    logger.info(
                        f"[AAD] Role changed for {user.email}: "
                        f"{acl_entry.role} -> {resolved_role}"
                    )
                    tr = await self.provisioning.get_tenant_and_role(
                        acl_entry.tenant_name, resolved_role
                    )
                    if tr:
                        _, new_role_id = tr
                        await self.provisioning.update_user_role(
                            acl_entry.id, new_role_id
                        )
                    acl_entry.role = resolved_role

                if acl_entry.app_access_status == "invited":
                    acl_entry.app_access_status = "active"
                user.role = acl_entry.role
                user.tenant_id = acl_entry.tenant_name
                user.app_access_status = acl_entry.app_access_status
                user.provider_user_id = (
                    acl_entry.provider_user_id or user.provider_user_id
                )
                user.id = str(acl_entry.id)
                await self.acl.update_status(acl_entry.id, "active")
                self._update_on_login(
                    user_id=acl_entry.id,
                    app_access_status=acl_entry.app_access_status,
                    provider_user_id=user.provider_user_id or None,
                    auth_broker_provider="aad",
                    auth_broker_sub=user.sub,
                )
            else:
                logger.info(
                    f"[AAD] Auto-provisioning user {user.email} "
                    f"with role={resolved_role}"
                )
                tr = await self.provisioning.get_tenant_and_role(
                    tenant_name, resolved_role
                )
                if not tr:
                    logger.error(
                        f"[AAD] Cannot resolve tenant/role for "
                        f"tenant={tenant_name}, role={resolved_role}"
                    )
                    raise AuthError("Tenant or role configuration error.")
                tenant_id, role_id = tr
                acl_dict = await self.provisioning.create_user_if_not_exists(
                    tenant_id=tenant_id,
                    role_id=role_id,
                    provider_user_id=user.provider_user_id or oid,
                    email=user.email,
                )
                if acl_dict:
                    user.role = acl_dict["role"]
                    user.tenant_id = acl_dict["tenant_name"]
                    user.app_access_status = "active"
                    user.id = acl_dict["id"]

            try:
                tenant_for_cache = user.tenant_id or tenant_name
                if tenant_for_cache:
                    await self.persona_cache.ensure_tam_cache_fresh(tenant_for_cache)
            except Exception as e:
                logger.warning(f"Failed to refresh TAM cache on login: {e}")

        else:
            acl_entry = await self.acl.get_acl_entry_by_sub(user.sub)
            if not acl_entry and user.email:
                acl_entry = await self.acl.get_acl_entry_by_email(user.email)

        # Bug B (kept): after auto-provisioning ``acl_entry`` is None, so the
        # session below ends up "user" / "unclaimed".
        if acl_entry:
            if acl_entry.app_access_status == "invited":
                acl_entry.app_access_status = "active"
            user.role = acl_entry.role
            user.tenant_id = acl_entry.tenant_name
            user.app_access_status = acl_entry.app_access_status
            user.provider_user_id = acl_entry.provider_user_id or user.provider_user_id
            user.id = str(acl_entry.id)
            await self.acl.update_status(acl_entry.id, "active")
            self._update_on_login(
                user_id=acl_entry.id,
                app_access_status=acl_entry.app_access_status,
                provider_user_id=user.provider_user_id or None,
                auth_broker_provider="aad",
                auth_broker_sub=user.sub,
                email_id=user.email or None,
            )

            try:
                if acl_entry.persona:
                    await self.persona_cache.ensure_cache_fresh(
                        acl_entry.tenant_name, acl_entry.persona
                    )
            except Exception as e:
                logger.warning(f"Failed to refresh persona cache on login: {e}")
        else:
            logger.warning(
                f"[AAD] No ACL entry for oid={user.provider_user_id}, "
                f"email={user.email} -- marking unclaimed"
            )
            user.role = "user"
            user.app_access_status = "unclaimed"

        session = await self.sessions.create(user, tokens)
        return {"session": session, "tokens": tokens}

    # ---------- refresh (/auth/refresh) ----------

    async def refresh(self, refresh_token: str) -> dict:
        """Refresh access token using refresh token from request body (Cognito only)."""
        try:
            new_tokens = await self.cognito.refresh_tokens(refresh_token)

            response = {
                "access_token": new_tokens.access_token,
                "expires_in": new_tokens.expires_in,
                "token_type": "Bearer",
            }

            # Include new refresh token if Cognito provided one (token rotation)
            if hasattr(new_tokens, "refresh_token") and new_tokens.refresh_token:
                response["refresh_token"] = new_tokens.refresh_token

            return response

        except Exception as e:
            raise TokenRefreshFailed(f"Token refresh failed: {str(e)}") from e

    # ---------- logout and session ----------

    async def logout_user(self, session_id: str | None) -> bool:
        """Logout user and revoke tokens"""
        if not session_id:
            return False

        session = await self.sessions.get(
            session_id, recover=self.authentication.recover_session
        )
        if session:
            try:
                # Bug C (kept): Cognito, whichever provider signed the user in.
                await self.cognito.revoke_token(session.tokens.refresh_token)
            except:  # noqa: E722
                pass  # Continue logout even if revocation fails

            await self.sessions.delete(session_id)
            return True

        return False

    async def get_user_session(self, session_id: str | None) -> Session | None:
        """Get user session if valid"""
        if not session_id:
            return None

        session = await self.sessions.get(
            session_id, recover=self.authentication.recover_session
        )

        if not session or session.is_expired():
            return None

        return session


__all__ = [
    "INTERNAL_LOGIN_DOMAINS_FILE",
    "LoginService",
    "client_hints",
    "internal_login_domains",
    "login_domains",
]
