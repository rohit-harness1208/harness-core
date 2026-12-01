"""Each role's scopes, cached in Redis per tenant.

One hash per tenant, ``{PRODUCT_CODE}:{tenant}:roles``, mapping a role name to
its comma-separated scopes. The role seeder writes it; the access middleware
and ``can_access`` read it. Copied from ``libs.acls.acl_service``,
``libs.acls.acl_middleware`` and ``libs.seeders.seed_default_role``.

Reads return the stored string as is. How it is split and compared is the
caller's: the middleware compares case-sensitively, ``can_access`` lowercases
both sides (``split_scopes`` is the split they share). Errors propagate; the
old callers' catch-and-log stays with the services.

Sync methods need a ``redis.Redis`` and the ``*_async`` ones a
``redis.asyncio.Redis``.
"""

from __future__ import annotations

from typing import Any

from control_plane.config import get_settings


def roles_key(product_code: str, tenant: str) -> str:
    """``<product_code>:<tenant>:roles``"""
    return f"{product_code}:{tenant}:roles"


def split_scopes(scopes_string: str | None) -> list[str]:
    """Comma-separated scopes as a list, blanks dropped; ``[]`` when unset."""
    if not scopes_string:
        return []
    return [scope.strip() for scope in scopes_string.split(",") if scope.strip()]


def join_scopes(scopes: list[str] | None) -> str:
    """The stored form: ``"scope1,scope2"``, or ``""`` for no scopes."""
    return ",".join(scopes) if scopes else ""


class RoleScopeRepository:
    def __init__(self, redis: Any, product_code: str | None = None) -> None:
        self._redis = redis
        self.product_code = product_code or get_settings().deployment.product_code

    def key(self, tenant: str) -> str:
        return roles_key(self.product_code, tenant)

    def get(self, tenant: str, role: str) -> str | None:
        """The role's stored scopes string, or ``None``."""
        return self._redis.hget(self.key(tenant), role)

    async def get_async(self, tenant: str, role: str) -> str | None:
        return await self._redis.hget(self.key(tenant), role)

    def get_all(self, tenant: str) -> dict[str, str]:
        """``{role_name: scopes_string}`` for the tenant."""
        return self._redis.hgetall(self.key(tenant))

    def set(self, tenant: str, role: str, scopes: list[str] | None) -> None:
        """Store the role's scopes (comma-separated)."""
        self._redis.hset(self.key(tenant), role, join_scopes(scopes))

    def clear(self, tenant: str) -> None:
        """Remove the tenant's hash."""
        self._redis.delete(self.key(tenant))
