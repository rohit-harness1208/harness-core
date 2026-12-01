"""What a signed-in user may do: the access rules, scope checks and admin gates.

Copied from ``libs.acls.acl_middleware`` (``ACLMiddleware``: the access rules
and the excluded paths), ``libs.acls.acl_service`` (``can_access``),
``libs.acls.permission_manager`` (``PermissionManager``: the scope lookup) and
``libs.commons.admin_gate``. No web framework: a refusal is an ``AuthError``
carrying the old status code and detail, and the web layer
(``auth/dependencies.py``) turns it into the old response.

The role-scope read is copied three ways, as before:

- the access rules read with the async client (2s timeouts), compare
  case-sensitively and treat any Redis error as "no scopes" (403);
- ``can_access`` reads with the sync client, defaults the role to ``"user"``
  and lowercases both sides; a Redis error is also "no scopes";
- the role seeder writes them (``services/role_seeding.py``).

Role scopes, feature-flag and feature-access rows are read under the
deployment's data tenant (``tenancy.tenant_key()``), not the user's own
``tenant_id``; the access rules still require the user to have one.
"""

from __future__ import annotations

from typing import Any, Protocol

from libs.logging.logging import get_logger

from control_plane.auth.domain.errors import (
    AccessCheckFailed,
    AccessDenied,
    FeatureNotFound,
    NotAuthenticated,
    TenantContextMissing,
)
from control_plane.auth.domain.roles import BASE_APPLICATION_ROLES
from control_plane.auth.domain.scopes import SCOPE_STORES
from control_plane.auth.domain.session import Session
from control_plane.auth.repositories.role_scopes import (
    RoleScopeRepository,
    split_scopes,
)
from control_plane.tenancy import tenant_key
from control_plane.tenancy.domain.feature_flags import (
    allowlist_identities,
    evaluate_allowlist_flag_config_for_identities,
    evaluate_flag_config_for_identities,
    feature_flag_identities,
)
from control_plane.tenancy.domain.user_attributes import UserAttributeSource

logger = get_logger(__name__)

# ---------- the paths the access rules skip ----------

DEFAULT_EXCLUDED_PATHS = (
    "/",
    "/health",
    "/favicon.ico",
    "/docs",
    "/redoc",
    "/openapi.json",
)


def excluded_paths(extra: list[str] | None = None) -> list[str]:
    """The default excluded paths followed by ``extra`` (the app's own list)."""
    return list(DEFAULT_EXCLUDED_PATHS) + (extra or [])


def is_path_excluded(path: str, excluded: list[str]) -> bool:
    """
    Check if path should be excluded from ACL checks.

    Supports:
    - Exact matches: "/health" matches "/health"
    - Prefix matches: "/api/auth" matches "/api/auth/login"

    Takes the ASGI scope path, which carries neither a query string nor a
    fragment, so a literal "?" or "#" here is a decoded %3F/%23 and must be
    treated as an ordinary path character rather than a delimiter.
    """
    for excluded_path in excluded:
        if excluded_path == "/" and path == "/":
            return True

        elif excluded_path != "/":
            if path == excluded_path:
                return True
            if path.startswith(excluded_path + "/"):
                return True

    return False


# ---------- the access rules (ACLMiddleware) ----------

ALLOWED_APP_ACCESS_STATUSES = ["active", "invited"]
NO_ROLE_OR_TENANT_DETAIL = "Access denied: User role or tenant information is missing"
NO_LOGIN_SCOPE_DETAIL = (
    "Access denied: Your role does not have permission to access this application. "
    "Please contact your administrator."
)


def status_denied_detail(user_app_status: str | None) -> str:
    return (
        f"Access denied: Please reach out to admins for access. "
        f"Your current access status is: {user_app_status or 'unclaimed'}"
    )


# ---------- the admin gate ----------

# One overall flag for the CRM Overview surface, independent of the CRM v2 flag
# (`crm_v2_<tenant>` / `is_crm_v2_enabled`): not derived from it, never falls
# back to it, and the two may be on or off in any combination.
CRM_OVERVIEW_FLAG_KEY = "is_crm_overview_enabled"

# The admin Feature Extract (JSON) management page. Its own flag, independent
# of the CRM Overview flag.
FEATURE_EXTRACT_MANAGEMENT_FLAG_KEY = "is_feature_extract_management_enabled"

# The pre-call usage dashboard: no role or ACL-scope check, the flag's email
# allowlist is the whole access decision, so it is evaluated with
# ``require_allowlist_feature_enabled``.
PRECALL_USAGE_FLAG_KEY = "is_precall_usage_dashboard_enabled"

SYSTEM_ADMIN_DENIED_DETAIL = "Access denied: this view is restricted to system admins."


def require_system_admin(user: Any) -> Any:
    """403 unless the caller holds the system-admin role itself."""
    if getattr(user, "role", None) != BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value:
        raise AccessDenied(SYSTEM_ADMIN_DENIED_DETAIL)
    return user


def feature_flag_tenant_key(user: Any, deployment_tenant: str | None = None) -> str:
    """The deployment's data tenant first, then the caller's token ``tenant_id``,
    lowercased and stripped; ``""`` when there is neither.

    Copied from ``libs.feature_flagging.feature_flagging.feature_flag_tenant_key``.
    ``deployment_tenant`` defaults to ``tenant_key()`` (the data tenant, which
    is the client's name unless its config sets ``data_tenant``).
    """
    if deployment_tenant is None:
        deployment_tenant = tenant_key()
    tenant = deployment_tenant or getattr(user, "tenant_id", "") or ""
    return tenant.strip().lower()


def require_tenant(user: Any, deployment_tenant: str | None = None) -> str:
    """The deploy's tenant key, normalized the way the CRM write path stores it.

    400 when there is no tenant context at all.
    """
    tenant = feature_flag_tenant_key(user, deployment_tenant)
    if not tenant:
        raise TenantContextMissing()
    return tenant


# ---------- scope checks (PermissionManager) ----------


def scope_definition(scope: str, scope_store: str) -> dict[str, str]:
    """The scope's ``{"key", "description"}``; ``ValueError`` when unknown."""
    store = SCOPE_STORES.get(scope_store)
    if not store:
        raise ValueError(f"Scope store '{scope_store}' not found")

    scope_def = store.get(scope)
    if not scope_def:
        raise ValueError(f"Scope '{scope}' not found in store '{scope_store}'")

    return scope_def


def scope_denied_detail(scope: str) -> str:
    return f"Insufficient permissions for scope: {scope}"


class TenantSettingReader(Protocol):
    """Tenancy's ``TenantSettingsService`` (only the tenant-named read is used)."""

    async def get_setting_for_tenant(
        self, tenant_name: str, setting_key: str
    ) -> dict[str, Any] | None: ...


class AccessService:
    def __init__(
        self,
        role_scopes: RoleScopeRepository,
        scope_checks: RoleScopeRepository,
        tenant_settings: TenantSettingReader,
        *,
        attributes: UserAttributeSource | None = None,
    ) -> None:
        """``role_scopes`` uses the async Redis client (access rules) and
        ``scope_checks`` the sync one (``can_access``). ``attributes`` is the
        client's user directory, for condition-shaped flags."""
        self.role_scopes = role_scopes
        self.scope_checks = scope_checks
        self.tenant_settings = tenant_settings
        self.attributes = attributes

    # ---------- access rules ----------

    async def check_access(self, user: Any, path: str = "") -> None:
        """The ``ACLMiddleware`` rules, in order; raises the first refusal.

        No user is 401. Then 403 unless the status is active or invited, 403
        without a role or tenant, and 403 unless the role's scopes hold ``*``
        or ``auth.login`` (case-sensitive). Any other error is a 500.
        """
        try:
            if not user:
                logger.warning(f"Unauthenticated request to protected path: {path}")
                raise NotAuthenticated()

            user_app_status = getattr(user, "app_access_status", None)

            if user_app_status not in ALLOWED_APP_ACCESS_STATUSES:
                logger.warning(
                    f"Access denied for user {getattr(user, 'email', 'unknown')} "
                    f"with app_access_status: {user_app_status}"
                )
                raise AccessDenied(status_denied_detail(user_app_status))

            user_role = getattr(user, "role", None)
            user_tenant_id = getattr(user, "tenant_id", None)

            if not user_role or not user_tenant_id:
                logger.warning(
                    f"User {getattr(user, 'email', 'unknown')} missing role or tenant_id"
                )
                raise AccessDenied(NO_ROLE_OR_TENANT_DETAIL)

            # The role ACL is the data tenant's; the user's own tenant only has
            # to be present.
            role_scopes = await self.get_login_role_scopes(tenant_key(), user_role)

            if "*" not in role_scopes and "auth.login" not in role_scopes:
                logger.warning(
                    f"Access denied for user {getattr(user, 'email', 'unknown')} "
                    f"with role {user_role} - missing 'auth.login' scope"
                )
                raise AccessDenied(NO_LOGIN_SCOPE_DETAIL)

        except (NotAuthenticated, AccessDenied):
            raise
        except Exception as e:
            logger.error(f"Error in ACL middleware: {e}", exc_info=True)
            raise AccessCheckFailed() from e

    async def get_login_role_scopes(self, tenant_id: str, role: str) -> list[str]:
        """The role's scopes as the access rules read them; ``[]`` on any error."""
        try:
            scopes_string = await self.role_scopes.get_async(tenant_id, role)

            if not scopes_string:
                logger.warning(
                    f"No scopes found in Redis for role '{role}' in tenant '{tenant_id}'"
                )
                return []

            return split_scopes(scopes_string)

        except Exception as e:
            logger.error(
                f"Error fetching role scopes from Redis for role '{role}': {e}",
                exc_info=True,
            )
            return []

    # ---------- scope checks ----------

    def get_role_scopes(self, tenant_id: Any, role: str) -> list[str]:
        """Get role scopes from Redis hash (sync); ``[]`` on any error."""
        try:
            return split_scopes(self.scope_checks.get(tenant_id, role))
        except Exception as e:
            logger.error(f"Error fetching role {role} from Redis: {e}", exc_info=True)
            return []

    def can_access(
        self,
        auth: Session | Any,
        scope: str | dict[str, str],
        role_name: str | None = None,
    ) -> bool:
        """
        Check if user has access to a specific scope.

        Note: app_access_status is checked by the access rules,
        this method only checks role-based scope permissions.
        """
        user = auth.user if isinstance(auth, Session) else auth
        # Get user's role (or use override)
        role = role_name or user.role or "user"

        # Fetch allowed scopes for this role from Redis
        allowed_scopes = self.get_role_scopes(tenant_key(), role)

        # Extract scope name
        scope_name = scope.lower() if isinstance(scope, str) else scope["key"].lower()

        # Check wildcard access
        if "*" in allowed_scopes:
            return True

        # Check specific scope
        has_access = scope_name.strip() in [s.lower().strip() for s in allowed_scopes]
        return has_access

    def check_scope(
        self,
        user: Any,
        scope_def: dict[str, str],
        *,
        optional: bool = False,
        status_code: int = 403,
        error_message: str,
    ) -> None:
        """``PermissionManager``'s check for an already-resolved user.

        No user: allowed when ``optional``, else 401 without
        ``WWW-Authenticate``. Then ``status_code``/``error_message`` unless
        ``can_access``.
        """
        if user or not optional:
            if not user:
                raise NotAuthenticated(scheme=None)

            if not self.can_access(user, scope_def):
                logger.warning(
                    f"Permission denied for user {getattr(user, 'email', 'unknown')} "
                    f"on scope {scope_def.get('key')}"
                )
                raise AccessDenied(error_message, status_code=status_code)

    # ---------- feature gates ----------

    async def require_feature_enabled(
        self, flag_key: str, tenant: str, user: Any, *, label: str | None = None
    ) -> None:
        """404 unless *flag_key* is enabled for this tenant/user.

        One read of the tenant's row, evaluated for the caller's sub and
        lowercased email; any error is off. ``is not None`` on purpose: an
        enabled flag whose record carries no ``config`` is an empty dict.
        """
        config = None
        try:
            record = await self.tenant_settings.get_setting_for_tenant(tenant, flag_key)
            config = evaluate_flag_config_for_identities(
                record, feature_flag_identities(user), tenant, source=self.attributes
            )
        except Exception as e:
            logger.error(
                f"Error evaluating tenant feature flag '{flag_key}' "
                f"in tenant '{tenant}': {e}"
            )
        if config is not None:
            return

        logger.info("feature gate closed: %s disabled for tenant=%s", flag_key, tenant)
        raise FeatureNotFound(f"{label or 'This feature'} not found")

    async def require_allowlist_feature_enabled(
        self, flag_key: str, tenant: str, user: Any, *, label: str | None = None
    ) -> None:
        """404 unless *flag_key* is a plain email/sub allowlist that lists this
        caller (verified email only). A read error also fails closed."""
        config = None
        try:
            record = await self.tenant_settings.get_setting_for_tenant(tenant, flag_key)
            config = evaluate_allowlist_flag_config_for_identities(
                record, allowlist_identities(user), tenant, source=self.attributes
            )
        except Exception:
            logger.exception("feature gate error: %s for tenant=%s", flag_key, tenant)

        # ``is not None``: an enabled flag with no ``config`` is an empty dict.
        if config is not None:
            return

        logger.info("feature gate closed: %s disabled for tenant=%s", flag_key, tenant)
        raise FeatureNotFound(f"{label or 'This feature'} not found")
