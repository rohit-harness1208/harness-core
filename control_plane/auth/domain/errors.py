"""Why a request was not let in, as plain exceptions (no web framework).

Each error carries the HTTP ``status_code`` and ``detail`` the old code
answered with; the web layer turns them into responses. The texts are copied
from ``libs.commons.auth.dependencies`` (401), ``libs.commons.access_password``
(403/503 with a machine-readable ``code``) and ``libs.commons.auth.bearer_auth``
(signing keys). The access and machine-key checks (``services/access.py``,
``services/machine_auth.py``) pass their old texts as ``detail``.
"""

from __future__ import annotations


class AuthError(Exception):
    """Base class; subclasses set the status code and default detail."""

    status_code: int = 500
    default_detail: str = "Authentication failed"
    # Machine-readable error code for the ``{"error": {"code": ...}}`` body,
    # where the old code sent one.
    code: str | None = None

    def __init__(self, detail: str | None = None) -> None:
        self.detail = self.default_detail if detail is None else detail
        super().__init__(self.detail)


class NotAuthenticated(AuthError):
    """No valid session cookie or bearer token."""

    status_code = 401
    default_detail = "Authentication required"

    def __init__(
        self, detail: str | None = None, *, scheme: str | None = "Bearer"
    ) -> None:
        super().__init__(detail)
        # Sent back as ``WWW-Authenticate``: ``Bearer`` or ``Cookie``; ``None``
        # sends no header (the old scope check's 401 had none).
        self.scheme = scheme


class AccessDenied(AuthError):
    """Signed in, but not allowed here.

    403 by default; a scope check can answer with its own status code.
    """

    status_code = 403
    default_detail = "Access denied"

    def __init__(self, detail: str | None = None, *, status_code: int = 403) -> None:
        super().__init__(detail)
        self.status_code = status_code


class AccessCheckFailed(AuthError):
    """The check itself failed; nothing is let in."""

    status_code = 500
    default_detail = "Internal server error"


class TenantContextMissing(AuthError):
    status_code = 400
    default_detail = "Tenant context missing from session"


class FeatureNotFound(AuthError):
    """A gated feature is off: 404, so the surface is not confirmed to exist."""

    status_code = 404
    default_detail = "This feature not found"


class InvalidCredentials(AuthError):
    """A machine caller's key or secret is missing or wrong (no ``WWW-Authenticate``)."""

    status_code = 401
    default_detail = "Unauthorized"


class NotConfigured(AuthError):
    """The server has no key or secret to compare against: fails closed.

    503 by default; the voice webhook secret answered 500.
    """

    status_code = 503
    default_detail = "Not configured"

    def __init__(self, detail: str | None = None, *, status_code: int = 503) -> None:
        super().__init__(detail)
        self.status_code = status_code


class AccessPasswordInvalid(AuthError):
    status_code = 403
    code = "access_password_invalid"
    default_detail = "Access password is invalid."


class AccessPasswordNotConfigured(AuthError):
    """No usable access password for the tenant: fails closed."""

    status_code = 503
    code = "access_password_not_configured"
    default_detail = "Access password is not configured for this tenant."


class SigningKeysUnavailable(AuthError):
    """The identity provider's signing keys could not be fetched or read."""

    status_code = 500
    default_detail = "Failed to fetch signing keys"


class LoginFailed(AuthError):
    """The sign-in callback failed (``/auth/callback``).

    400 for a provider error or a missing code, else 500: as before, every
    error raised while completing the login becomes a 500 whose detail is
    ``"Authentication failed: <error>"``.
    """

    status_code = 500
    default_detail = "Authentication failed"

    def __init__(self, detail: str | None = None, *, status_code: int = 500) -> None:
        super().__init__(detail)
        self.status_code = status_code


class TokenRefreshFailed(AuthError):
    """``/auth/refresh`` could not refresh the tokens."""

    status_code = 401
    default_detail = "Token refresh failed"
