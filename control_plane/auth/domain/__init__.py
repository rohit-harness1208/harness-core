"""Business objects, rules, ports and events. No database, HTTP or vendor code."""

from control_plane.auth.domain.access_password import (
    ACCESS_PASSWORD_HEADER,
    check_password,
    hash_password,
    parse_record,
)
from control_plane.auth.domain.acl_entry import AclEntry
from control_plane.auth.domain.errors import (
    AccessCheckFailed,
    AccessDenied,
    AccessPasswordInvalid,
    AccessPasswordNotConfigured,
    AuthError,
    FeatureNotFound,
    InvalidCredentials,
    LoginFailed,
    NotAuthenticated,
    NotConfigured,
    SigningKeysUnavailable,
    TenantContextMissing,
    TokenRefreshFailed,
)
from control_plane.auth.domain.group_roles import resolve_role
from control_plane.auth.domain.headers import (
    REDACTED,
    SENSITIVE_HEADERS,
    is_sensitive_header,
    redact_headers,
)
from control_plane.auth.domain.login import (
    InternalLoginDomains,
    LoginOptions,
    SsoOption,
)
from control_plane.auth.domain.roles import (
    ADMIN_ROLES,
    BASE_APPLICATION_ROLES,
    Role,
    is_crm_admin,
)
from control_plane.auth.domain.scopes import (
    SCOPE_STORES,
    get_all_scope_keys,
    get_scope_by_key,
)
from control_plane.auth.domain.session import SESSION_TTL_SECONDS, Session
from control_plane.auth.domain.tokens import (
    bearer_token,
    is_aad_issuer,
    is_aad_token,
    parse_state,
    peek_issuer,
    unverified_claims,
    user_from_cognito_claims,
)
from control_plane.auth.domain.user import Tokens, User

__all__ = [
    "ACCESS_PASSWORD_HEADER",
    "ADMIN_ROLES",
    "BASE_APPLICATION_ROLES",
    "REDACTED",
    "SCOPE_STORES",
    "SENSITIVE_HEADERS",
    "SESSION_TTL_SECONDS",
    "AccessCheckFailed",
    "AccessDenied",
    "AccessPasswordInvalid",
    "AccessPasswordNotConfigured",
    "AclEntry",
    "AuthError",
    "FeatureNotFound",
    "InternalLoginDomains",
    "InvalidCredentials",
    "LoginFailed",
    "LoginOptions",
    "NotAuthenticated",
    "NotConfigured",
    "Role",
    "Session",
    "SigningKeysUnavailable",
    "SsoOption",
    "TenantContextMissing",
    "TokenRefreshFailed",
    "Tokens",
    "User",
    "bearer_token",
    "check_password",
    "get_all_scope_keys",
    "get_scope_by_key",
    "hash_password",
    "is_aad_issuer",
    "is_aad_token",
    "is_crm_admin",
    "is_sensitive_header",
    "parse_record",
    "parse_state",
    "peek_issuer",
    "redact_headers",
    "resolve_role",
    "unverified_claims",
    "user_from_cognito_claims",
]
