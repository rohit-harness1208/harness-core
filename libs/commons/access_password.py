"""Shared access password: a second gate, after sign-in and role checks, for
internal-only routes (first user: ``/api/admin/feature_access/*``).

The client sends the password in the ``X-Access-Password`` header (over TLS).
The tenant's ``tenant_settings`` row ``access_password`` holds only a salted
PBKDF2 hash — never the plaintext:

    {"algorithm": "pbkdf2_sha256", "iterations": 600000,
     "salt": "<base64>", "hash": "<base64>"}

Generate it with ``python -m libs.database.scripts.hash_access_password``.

- header missing / wrong → 403 ``access_password_invalid``
- row missing / malformed / unreadable → 503 ``access_password_not_configured``
  (fails CLOSED: no configured password never means "open")

The header is in ``libs.security.sensitive_headers.SENSITIVE_HEADERS``, so it
is redacted from Sentry; the request logger never logs headers. The row is a
server-only key: ``/tenant/settings`` never returns it (see
``tenant_settings_repository.SERVER_ONLY_SETTING_KEYS``).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import time
from typing import Any, Optional

from fastapi import Request

from libs.commons.admin_gate import require_tenant
from libs.commons.api_error import ApiError
from libs.commons.auth.dependencies import get_required_user
from libs.commons.server_only_settings import ACCESS_PASSWORD_KEY
from libs.logging.logging import get_logger

logger = get_logger(__name__)

ACCESS_PASSWORD_HEADER = "X-Access-Password"
ALGORITHM = "pbkdf2_sha256"
DEFAULT_ITERATIONS = 600_000  # OWASP 2023 guidance for PBKDF2-HMAC-SHA256
MIN_ITERATIONS = 100_000
MAX_ITERATIONS = 5_000_000
SALT_BYTES = 16

# A verified (tenant, stored hash, password digest) skips the PBKDF2 cost for
# a few minutes; the admin panel makes many calls per page. In-process only.
_CACHE_TTL_SECONDS = 300
_CACHE_MAX = 64
_verified: dict[tuple[str, str, str], float] = {}


def _invalid() -> ApiError:
    return ApiError(403, "access_password_invalid", "Access password is invalid.")


def _not_configured() -> ApiError:
    return ApiError(
        503,
        "access_password_not_configured",
        "Access password is not configured for this tenant.",
    )


def hash_password(
    password: str, *, iterations: int = DEFAULT_ITERATIONS, salt: Optional[bytes] = None
) -> dict[str, Any]:
    """The ``tenant_settings`` value for ``password`` (fresh random salt)."""
    import os

    salt = salt if salt is not None else os.urandom(SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return {
        "algorithm": ALGORITHM,
        "iterations": iterations,
        "salt": base64.b64encode(salt).decode(),
        "hash": base64.b64encode(digest).decode(),
    }


def _parse_record(record: Any) -> Optional[tuple[int, bytes, bytes]]:
    if not isinstance(record, dict) or record.get("algorithm") != ALGORITHM:
        return None
    iterations = record.get("iterations")
    if (
        not isinstance(iterations, int)
        or isinstance(iterations, bool)
        or not MIN_ITERATIONS <= iterations <= MAX_ITERATIONS
    ):
        return None
    try:
        salt = base64.b64decode(record["salt"], validate=True)
        expected = base64.b64decode(record["hash"], validate=True)
    except (KeyError, TypeError, ValueError, binascii.Error):
        return None
    if len(salt) < 8 or len(expected) < 16:
        return None
    return iterations, salt, expected


def check_password(password: str, record: Any) -> bool:
    """Constant-time check of ``password`` against a stored record. Raises
    the not-configured error for a malformed record."""
    parsed = _parse_record(record)
    if parsed is None:
        raise _not_configured()
    iterations, salt, expected = parsed
    actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return hmac.compare_digest(actual, expected)


async def _load_record(tenant: str) -> Any:
    from libs.database.tenant_settings_repository import get_tenant_setting_async

    return await get_tenant_setting_async(tenant, ACCESS_PASSWORD_KEY)


async def verify_access_password(request: Request, tenant: str) -> None:
    """Raise unless the request carries this tenant's access password."""
    try:
        record = await _load_record(tenant)
    except Exception:
        logger.exception("access password lookup failed for tenant=%s", tenant)
        raise _not_configured()
    if record is None or _parse_record(record) is None:
        logger.warning("access password not configured for tenant=%s", tenant)
        raise _not_configured()

    password = request.headers.get(ACCESS_PASSWORD_HEADER)
    if not password:
        raise _invalid()

    key = (
        tenant,
        str(record.get("hash")),
        hashlib.sha256(password.encode()).hexdigest(),
    )
    now = time.monotonic()
    seen = _verified.get(key)
    if seen is not None and now - seen < _CACHE_TTL_SECONDS:
        return

    # PBKDF2 is deliberately slow: keep it off the event loop.
    if not await asyncio.to_thread(check_password, password, record):
        logger.info("access password rejected for tenant=%s", tenant)
        raise _invalid()
    if len(_verified) >= _CACHE_MAX:
        _verified.clear()
    _verified[key] = now


async def require_access_password(request: Request) -> None:
    """FastAPI dependency form, for routes that resolve the tenant themselves
    from the signed-in user. Use it after the route's own role check."""
    user = await get_required_user(request)
    await verify_access_password(request, require_tenant(user))
