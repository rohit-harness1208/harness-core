"""Shared access password: a second gate, after sign-in and role checks, for
internal-only routes (first user: ``/api/admin/feature_access/*``).

Copied from ``libs.commons.access_password`` (``verify_access_password``); the
PBKDF2 parts are in ``domain/access_password.py``. The client sends the
password in the ``X-Access-Password`` header (over TLS); the tenant's
server-only ``tenant_settings`` row ``access_password`` holds a salted hash.

- header missing / wrong → 403 ``access_password_invalid``
- row missing / malformed / unreadable → 503 ``access_password_not_configured``
  (fails CLOSED: no configured password never means "open")

A verified (tenant, stored hash, password digest) skips the PBKDF2 cost for
five minutes; the admin panel makes many calls per page. In-process only,
cleared when it reaches 64 entries.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any, Protocol

from libs.logging.logging import get_logger

from control_plane.auth.domain.access_password import check_password, parse_record
from control_plane.auth.domain.errors import (
    AccessPasswordInvalid,
    AccessPasswordNotConfigured,
)
from control_plane.tenancy.domain.server_only_settings import ACCESS_PASSWORD_KEY

logger = get_logger(__name__)

CACHE_TTL_SECONDS = 300
CACHE_MAX = 64
_verified: dict[tuple[str, str, str], float] = {}


def clear_cache() -> None:
    """Forget verified passwords (for tests)."""
    _verified.clear()


class TenantSettingReader(Protocol):
    """Tenancy's ``TenantSettingsService`` (only the tenant-named read is used)."""

    async def get_setting_for_tenant(
        self, tenant_name: str, setting_key: str
    ) -> dict[str, Any] | None: ...


class AccessPasswordService:
    def __init__(self, tenant_settings: TenantSettingReader) -> None:
        self.tenant_settings = tenant_settings

    async def _load_record(self, tenant: str) -> Any:
        return await self.tenant_settings.get_setting_for_tenant(
            tenant, ACCESS_PASSWORD_KEY
        )

    async def verify_access_password(self, password: str | None, tenant: str) -> None:
        """Raise unless ``password`` (the header value) is this tenant's."""
        try:
            record = await self._load_record(tenant)
        except Exception:
            logger.exception("access password lookup failed for tenant=%s", tenant)
            raise AccessPasswordNotConfigured()
        if record is None or parse_record(record) is None:
            logger.warning("access password not configured for tenant=%s", tenant)
            raise AccessPasswordNotConfigured()

        if not password:
            raise AccessPasswordInvalid()

        key = (
            tenant,
            str(record.get("hash")),
            hashlib.sha256(password.encode()).hexdigest(),
        )
        now = time.monotonic()
        seen = _verified.get(key)
        if seen is not None and now - seen < CACHE_TTL_SECONDS:
            return

        # PBKDF2 is deliberately slow: keep it off the event loop.
        if not await asyncio.to_thread(check_password, password, record):
            logger.info("access password rejected for tenant=%s", tenant)
            raise AccessPasswordInvalid()
        if len(_verified) >= CACHE_MAX:
            _verified.clear()
        _verified[key] = now
