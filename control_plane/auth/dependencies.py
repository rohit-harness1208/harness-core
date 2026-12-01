"""FastAPI dependencies for auth: the only module in ``auth/`` that imports FastAPI.

Copied from ``libs.commons.auth.dependencies`` (who is calling),
``libs.acls.acl_middleware`` (the access rules, now ``get_current_user``),
``libs.acls.permission_manager`` (``require_scope``),
``feature_access.routes.admin.common`` (role, then access password),
``libs.commons.access_password`` and the three machine-key checks. The rules
themselves are in ``services/``; this module reads the request, calls them and
turns an ``AuthError`` into the old response:

- an error with a ``code`` (the access password) is re-raised as is and
  rendered by ``auth_error_handler`` in the old ``ApiError`` envelope, so the
  app must register ``app.add_exception_handler(AuthError, auth_error_handler)``;
- any other becomes an ``HTTPException`` with the same status, detail and
  ``WWW-Authenticate`` header.

Authentication runs once per request: every user dependency goes through
``_resolve_user``, which FastAPI caches per request. Routes that use none of
them never authenticate. The services are built once (``functools.cache``)
and can be swapped in tests with ``app.dependency_overrides``.

The one intended difference: a lowercase ``bearer`` scheme is accepted
(``HTTPBearer`` ignores case; the old parser wanted ``Bearer``).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Annotated, Any, NamedTuple, NoReturn

from fastapi import Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyCookie, HTTPAuthorizationCredentials, HTTPBearer
from libs.logging.logging import get_logger

from control_plane.auth.domain.access_password import ACCESS_PASSWORD_HEADER
from control_plane.auth.domain.cookies import COOKIE_NAME
from control_plane.auth.domain.errors import AuthError, NotAuthenticated
from control_plane.auth.domain.roles import ADMIN_ROLES, BASE_APPLICATION_ROLES
from control_plane.auth.domain.session import Session
from control_plane.auth.domain.user import User
from control_plane.auth.repositories import redis_clients
from control_plane.auth.repositories.persona_cache import PersonaCacheRepository
from control_plane.auth.repositories.role_scopes import RoleScopeRepository
from control_plane.auth.repositories.session_store import SessionStore
from control_plane.auth.repositories.users import UserRepository
from control_plane.auth.services.access import (
    SYSTEM_ADMIN_DENIED_DETAIL,
    AccessService,
    excluded_paths,
    is_path_excluded,
    require_tenant,
    scope_definition,
    scope_denied_detail,
)
from control_plane.auth.services.access_password import AccessPasswordService
from control_plane.auth.services.authentication import AuthenticationService
from control_plane.auth.services.group_roles import GroupRoleService
from control_plane.auth.services.login import LoginService
from control_plane.auth.services.machine_auth import (
    PARTNER_API_KEY_HEADER,
    MachineAuthService,
)
from control_plane.auth.services.redirects import RedirectService
from control_plane.connectors.identity.azure_ad import AzureAdConnector
from control_plane.connectors.identity.cognito import CognitoConnector
from control_plane.database import engine
from control_plane.tenancy import (
    TenantContext,
    TenantSettingsService,
    UserAttributeSource,
    get_extensions,
    get_tenant_context,
)

logger = get_logger(__name__)

# The old feature-access admin gate's text, the one gate on ADMIN_ROLES.
ADMIN_DENIED_DETAIL = "Access denied: feature access management is for admins."

bearer_scheme = HTTPBearer(auto_error=False)
cookie_scheme = APIKeyCookie(name=COOKIE_NAME, auto_error=False)


# ---------- services, built once ----------


@cache
def get_authentication_service() -> AuthenticationService:
    return AuthenticationService(SessionStore.from_settings(), CognitoConnector())


@cache
def get_tenant_settings_service() -> TenantSettingsService:
    return TenantSettingsService(get_tenant_context())


@cache
def get_access_service() -> AccessService:
    # The client's UserAttributeSource feeds the feature gates' persona / TA
    # conditions, as the old admin gate read them through the user seeder. A
    # client without one: condition-shaped flags fail closed.
    return AccessService(
        RoleScopeRepository(redis_clients.async_client()),
        RoleScopeRepository(redis_clients.sync_client()),
        get_tenant_settings_service(),
        attributes=get_extensions().get(UserAttributeSource, None),
    )


@cache
def get_access_password_service() -> AccessPasswordService:
    return AccessPasswordService(get_tenant_settings_service())


@cache
def get_machine_auth_service() -> MachineAuthService:
    return MachineAuthService(get_tenant_settings_service())


def _users_by_persona(
    tenant_name: str, persona: str, status: str = "active"
) -> list[dict[str, Any]]:
    """Users of a persona for the login persona-cache refresh (one transaction)."""
    with engine.transaction() as session:
        return UserRepository(session).get_users_by_persona(
            tenant_name, persona, status
        )


async def _users_by_persona_async(
    tenant_name: str, persona: str, status: str = "active"
) -> list[dict[str, Any]]:
    async with engine.async_transaction() as session:
        return await UserRepository(session).get_users_by_persona_async(
            tenant_name, persona, status
        )


@cache
def get_redirect_service() -> RedirectService:
    return RedirectService()


@cache
def get_login_service() -> LoginService:
    """Sign-in: reuses the session store, Cognito and provisioning of
    ``get_authentication_service``; Azure strips the client's username domain."""
    authentication = get_authentication_service()
    azure = AzureAdConnector(get_tenant_context().config.identity_username_domain)
    return LoginService(
        sessions=authentication.sessions,
        cognito=authentication.cognito,
        azure=azure,
        authentication=authentication,
        provisioning=authentication.provisioning,
        group_roles=GroupRoleService(azure, get_tenant_settings_service()),
        persona_cache=PersonaCacheRepository.from_settings(
            _users_by_persona, _users_by_persona_async
        ),
        redirects=get_redirect_service(),
    )


# ---------- errors ----------


def auth_error_response(exc: AuthError) -> JSONResponse:
    """The old response for ``exc``: the ``ApiError`` envelope when it has a
    ``code``, else ``{"detail": ...}`` with its ``WWW-Authenticate`` header."""
    if exc.code:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "code": exc.status_code,
                "success": False,
                "message": exc.detail,
                "error": {"code": exc.code, "message": exc.detail},
            },
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=_headers(exc),
    )


async def auth_error_handler(request: Request, exc: AuthError) -> JSONResponse:
    return auth_error_response(exc)


def _headers(exc: AuthError) -> dict[str, str] | None:
    if isinstance(exc, NotAuthenticated) and exc.scheme:
        return {"WWW-Authenticate": exc.scheme}
    return None


def _raise(exc: AuthError) -> NoReturn:
    if exc.code:
        raise exc
    raise HTTPException(
        status_code=exc.status_code, detail=exc.detail, headers=_headers(exc)
    ) from exc


# ---------- who is calling ----------


class _Resolved(NamedTuple):
    user: User | None
    error: Exception | None


def _authorization(credentials: HTTPAuthorizationCredentials | None) -> str | None:
    """The ``Authorization`` value the service parses (scheme in any case)."""
    if credentials is None:
        return None
    return f"Bearer {credentials.credentials}"


async def _resolve_user(
    session_id: Annotated[str | None, Depends(cookie_scheme)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    auth: Annotated[AuthenticationService, Depends(get_authentication_service)],
) -> _Resolved:
    """The one authentication per request (cached by FastAPI): the session
    cookie first, then the bearer token. An error is kept, not raised, so each
    dependency answers it the way its old counterpart did."""
    try:
        user = await auth.get_current_user(session_id, _authorization(credentials))
    except Exception as e:
        return _Resolved(None, e)
    return _Resolved(user, None)


async def get_session(
    session_id: Annotated[str | None, Depends(cookie_scheme)],
    auth: Annotated[AuthenticationService, Depends(get_authentication_service)],
) -> Session | None:
    """The session from the cookie (no bearer), or ``None``."""
    return await auth.get_session(session_id)


async def get_optional_user(
    resolved: Annotated[_Resolved, Depends(_resolve_user)],
) -> User | None:
    """The caller, or ``None``. An error while authenticating propagates."""
    if resolved.error is not None:
        raise resolved.error
    return resolved.user


async def get_authenticated_user(
    user: Annotated[User | None, Depends(get_optional_user)],
) -> User:
    """The caller; 401 ``Authentication required`` with ``WWW-Authenticate: Bearer``."""
    if not user:
        _raise(NotAuthenticated())
    return user


async def get_current_user(
    request: Request,
    resolved: Annotated[_Resolved, Depends(_resolve_user)],
    access: Annotated[AccessService, Depends(get_access_service)],
) -> User:
    """The caller, after the access rules the old ``ACLMiddleware`` applied:
    401 when not signed in, 403 per rule, 500 when anything fails."""
    if resolved.error is not None:
        logger.error(f"Error in ACL middleware: {resolved.error}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")
    try:
        await access.check_access(resolved.user, request.url.path)
    except AuthError as e:
        _raise(e)
    return resolved.user


async def get_current_user_for(
    request: Request, auth: AuthenticationService, access: AccessService
) -> User:
    """``get_current_user`` for a request whose route does not declare it.

    Reads the session cookie and the bearer token the way the dependencies
    do, then applies the same access rules with the same errors. For a
    router-level check that must skip some paths without authenticating them
    (``api``'s ``legacy_access``).
    """
    resolved = await _resolve_user(
        await cookie_scheme(request), await bearer_scheme(request), auth
    )
    return await get_current_user(request, resolved, access)


# ---------- roles and scopes ----------


@cache
def require_role(*roles: str, detail: str = "Access denied") -> Any:
    """A dependency: the current user, 403 ``detail`` unless their role is one
    of ``roles``. Cached, so the same arguments give the same dependency."""
    allowed = frozenset(roles)

    async def dependency(
        user: Annotated[User, Depends(get_current_user)],
    ) -> User:
        if getattr(user, "role", None) not in allowed:
            raise HTTPException(status_code=403, detail=detail)
        return user

    return dependency


@cache
def require_scope(
    scope: str,
    store: str,
    detail: str | None = None,
    *,
    status_code: int = 403,
    optional: bool = False,
) -> Any:
    """A dependency checking one scope, as ``PermissionManager`` did.

    The scope is looked up now, so an unknown store or scope is a
    ``ValueError`` when the route is defined. A missing user is 401 without
    ``WWW-Authenticate`` (allowed when ``optional``); a role without the scope
    gets ``status_code`` and ``detail`` (default ``Insufficient permissions
    for scope: <scope>``). It does not apply the access rules: use it with
    ``CurrentUser`` (or a router dependency on it) as routes sat behind the
    middleware before.
    """
    scope_def = scope_definition(scope, store)
    message = detail or scope_denied_detail(scope)

    async def dependency(
        user: Annotated[User | None, Depends(get_optional_user)],
        access: Annotated[AccessService, Depends(get_access_service)],
    ) -> User | None:
        try:
            access.check_scope(
                user,
                scope_def,
                optional=optional,
                status_code=status_code,
                error_message=message,
            )
        except AuthError as e:
            _raise(e)
        return user

    return dependency


OptionalUser = Annotated[User | None, Depends(get_optional_user)]
CurrentUser = Annotated[User, Depends(get_current_user)]
# The deployment's tenant; ``.data_tenant`` is whose rows a route reads.
CurrentTenant = Annotated[TenantContext, Depends(get_tenant_context)]
AdminUser = Annotated[
    User,
    Depends(require_role(*sorted(ADMIN_ROLES), detail=ADMIN_DENIED_DETAIL)),
]
SystemAdminUser = Annotated[
    User,
    Depends(
        require_role(
            BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value,
            detail=SYSTEM_ADMIN_DENIED_DETAIL,
        )
    ),
]


# ---------- access password ----------


async def require_access_password(
    request: Request,
    user: AdminUser,
    passwords: Annotated[AccessPasswordService, Depends(get_access_password_service)],
) -> None:
    """The shared access password for the caller's tenant (``X-Access-Password``).

    Depends on ``AdminUser``, so the role is always checked first and a
    non-admin learns nothing about the password.
    """
    try:
        await passwords.verify_access_password(
            request.headers.get(ACCESS_PASSWORD_HEADER), require_tenant(user)
        )
    except AuthError as e:
        _raise(e)


# ---------- feature access ----------


def require_feature(feature_key: str) -> Callable:
    """FastAPI dependency: 403 unless ``feature_key`` is on for the caller.

    Copied from ``libs.feature_access.access.require_feature``: the caller is
    ``get_authenticated_user`` (the old ``get_required_user``: sign-in only, no
    access-rule decision), the tenant auth's ``require_tenant``. A key that does not exist (or was deleted) is off.
    Fails closed: an error while evaluating is a 403, never an accidental
    allow. (No route uses it yet, as before.)
    """

    async def _dependency(
        user: Annotated[User, Depends(get_authenticated_user)],
    ) -> User:
        from control_plane.auth.services.feature_access.access import (
            flags_for_user,
        )

        try:
            tenant = require_tenant(user)
        except AuthError as e:
            _raise(e)
        try:
            _ctx, flags = await flags_for_user(user, tenant)
        except Exception:
            logger.exception("feature access check failed: %s", feature_key)
            flags = {}
        if not flags.get(feature_key, False):
            raise HTTPException(
                status_code=403,
                detail=f"Access denied: feature '{feature_key}' is not enabled.",
            )
        return user

    return _dependency


# ---------- machine callers ----------


def require_partner_api_key(
    tenant_name: str,
    machine: Annotated[MachineAuthService, Depends(get_machine_auth_service)],
    x_crmread_api_key: Annotated[
        str | None, Header(alias=PARTNER_API_KEY_HEADER)
    ] = None,
) -> None:
    """The partner CRM-read key for the tenant in the path (``{tenant_name}``)."""
    try:
        machine.verify_partner_api_key(tenant_name, x_crmread_api_key)
    except AuthError as e:
        _raise(e)


def require_voice_webhook_secret(
    request: Request,
    machine: Annotated[MachineAuthService, Depends(get_machine_auth_service)],
) -> None:
    """voice-vendor headers when ``X-acme-Source`` is ``vox``, else the
    VAPI webhook secret (the vox check never compares a secret: known bug)."""
    try:
        machine.verify_voice_request(request.headers)
    except AuthError as e:
        _raise(e)


def check_voice_secret(request: Request) -> None:
    """``require_voice_webhook_secret`` built and run inside a handler, as the
    old voice routes ran their validators (a failure there is the handler's
    error, not one before it). Shared by the voice webhook and workflow tools."""
    require_voice_webhook_secret(request, get_machine_auth_service())


__all__ = [
    "ADMIN_DENIED_DETAIL",
    "check_voice_secret",
    "require_feature",
    "AdminUser",
    "CurrentUser",
    "OptionalUser",
    "SystemAdminUser",
    "auth_error_handler",
    "auth_error_response",
    "bearer_scheme",
    "cookie_scheme",
    "excluded_paths",
    "get_access_password_service",
    "get_access_service",
    "get_authenticated_user",
    "get_authentication_service",
    "get_current_user",
    "get_current_user_for",
    "get_login_service",
    "get_machine_auth_service",
    "get_optional_user",
    "get_redirect_service",
    "get_session",
    "get_tenant_settings_service",
    "is_path_excluded",
    "require_access_password",
    "require_partner_api_key",
    "require_role",
    "require_scope",
    "require_voice_webhook_secret",
]
