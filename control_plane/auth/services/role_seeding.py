"""Default roles per tenant: inserted if missing, then every SQL role mirrored to Redis.

Copied from ``libs.seeders.seed_default_role.RolesSeeder`` (the script's
``main`` is not copied; the app only calls ``seed_default_roles``).

- Only inserts roles if they don't exist (preserves manual SQL changes).
- Redis is seeded from actual SQL values (SQL is source of truth), into the
  ``{PRODUCT_CODE}:{tenant}:roles`` hash (``RoleScopeRepository``).

Each old repository call opened and committed its own database session; here
each runs in its own ``transaction()``. As before, a failed tenant listing
gives no tenants, while a failed role write or read propagates.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

from libs.logging.logging import get_logger

from control_plane.auth.domain.roles import BASE_APPLICATION_ROLES
from control_plane.auth.repositories import redis_clients
from control_plane.auth.repositories.role_scopes import (
    RoleScopeRepository,
    split_scopes,
)
from control_plane.auth.repositories.roles import RoleRepository
from control_plane.database import engine
from control_plane.tenancy.repositories.tenants import TenantRepository

logger = get_logger(__name__)


def default_role_templates() -> list[dict[str, Any]]:
    """The roles every tenant starts with."""
    return [
        {
            "role": BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value,
            "displayName": "Super Admin",
            "allowedScopes": ["*"],
        },
        {
            "role": BASE_APPLICATION_ROLES.acme_ADMIN_USER.value,
            "displayName": "acme Admin User",
            "allowedScopes": [
                "auth.login",
                "user.create",
                "user.read",
                "user.update",
                "user.delete",
                "user.list",
            ],
        },
        {
            "role": BASE_APPLICATION_ROLES.acme_USER.value,
            "displayName": "acme User",
            "allowedScopes": ["auth.login"],
        },
        {
            "role": BASE_APPLICATION_ROLES.TENANT_ADMIN_USER.value,
            "displayName": "Tenant Admin User",
            "allowedScopes": [
                "auth.login",
                "user.create",
                "user.read",
                "user.update",
                "user.delete",
                "user.list",
                "metrics.view_user_activity",
            ],
        },
        {
            "role": BASE_APPLICATION_ROLES.TENANT_ACCESS_ADMIN.value,
            "displayName": "Tenant Access Admin",
            "allowedScopes": [
                "auth.login",
                "user.create",
                "user.read",
                "user.update",
                "user.delete",
                "user.list",
            ],
        },
        {
            "role": BASE_APPLICATION_ROLES.USER.value,
            "displayName": "User",
            "allowedScopes": ["auth.login"],
        },
    ]


class RoleSeedingService:
    def __init__(
        self,
        role_scopes: RoleScopeRepository,
        *,
        transaction: Callable[[], AbstractContextManager[Any]] | None = None,
    ) -> None:
        self.role_scopes = role_scopes
        self._transaction = transaction or engine.transaction

    @classmethod
    def from_settings(cls) -> RoleSeedingService:
        """With the seeder's Redis client (retries DNS errors), as before."""
        return cls(RoleScopeRepository(redis_clients.seeder_client()))

    def get_all_tenants(self) -> list[dict[str, Any]]:
        """Fetch all tenants from PostgreSQL (tenants table)."""
        try:
            with self._transaction() as session:
                tenants = TenantRepository(session).list_all()
            logger.info(f"Found {len(tenants)} tenants")
            return tenants
        except Exception as e:
            logger.error(f"Error fetching tenants: {e}")
            return []

    def seed_default_roles(self) -> list[dict[str, Any]]:
        """
        Seed default roles into PostgreSQL (roles table) and Redis for each tenant.

        - Only inserts roles if they don't exist (preserves manual SQL changes)
        - Redis is seeded from actual SQL values (SQL is source of truth)
        """
        tenants = self.get_all_tenants()

        if not tenants:
            logger.warning("No tenants found. Skipping role seeding.")
            return []

        templates = default_role_templates()

        all_seeded_roles = []

        for tenant in tenants:
            tenant_name_str = tenant.get("tenant_name")
            tenant_id_pg = tenant.get("id")
            if not tenant_name_str or not tenant_id_pg:
                logger.warning(f"Skipping tenant missing tenant_name or id: {tenant}")
                continue

            logger.info(f"Seeding roles for tenant: {tenant_name_str}")

            # Step 1: Ensure default roles exist in SQL (without overwriting existing ones)
            for role_template in templates:
                role_name = role_template["role"]
                with self._transaction() as session:
                    RoleRepository(session).upsert_role(
                        tenant_id_pg=tenant_id_pg,
                        role_name=role_name,
                        display_name=role_template["displayName"],
                        allowed_scopes=role_template["allowedScopes"],
                        creator="system",
                        update_existing=False,  # Don't overwrite existing roles - SQL is source of truth
                    )

            # Step 2: Read ALL roles for this tenant from SQL (including manual additions)
            with self._transaction() as session:
                sql_roles = RoleRepository(session).get_roles_by_tenant(tenant_id_pg)
            logger.info(
                f"Found {len(sql_roles)} roles in SQL for tenant {tenant_name_str}"
            )

            # Step 3: Seed Redis from actual SQL values (not from hardcoded templates)
            for role in sql_roles:
                self.store_role_in_redis(role, tenant_name_str)
                all_seeded_roles.append(role)

        return all_seeded_roles

    def store_role_in_redis(self, role: dict[str, Any], tenant_id: str) -> bool:
        """Store role in Redis hash with comma-separated scopes"""
        try:
            role_name = role.get(
                "role_name"
            )  # Use the original role name without tenant prefix
            scopes = role.get("allowedScopes", [])

            # HSET <product_code>:<tenant_id>:roles role_name "scope1,scope2,scope3"
            self.role_scopes.set(tenant_id, role_name, scopes)

            logger.debug(
                f"Stored role '{role_name}' in Redis key '{self.role_scopes.key(tenant_id)}'"
            )
            return True

        except Exception as e:
            logger.error(f"Error storing role in Redis: {e}")
            return False

    def get_role_scopes_from_redis(self, role_name: str, tenant_id: str) -> list[str]:
        """Get role scopes from Redis hash for a specific tenant"""
        try:
            return split_scopes(self.role_scopes.get(tenant_id, role_name))
        except Exception as e:
            logger.error(f"Error getting role scopes from Redis: {e}")
            return []

    def get_all_roles_from_redis(self, tenant_id: str) -> dict[str, list[str]]:
        """Get all roles from Redis hash for a specific tenant"""
        try:
            roles_hash = self.role_scopes.get_all(tenant_id)
            # Convert comma-separated strings back to lists
            return {
                role_name: [
                    scope.strip() for scope in scopes_string.split(",") if scope.strip()
                ]
                for role_name, scopes_string in roles_hash.items()
            }
        except Exception as e:
            logger.error(f"Error getting all roles from Redis: {e}")
            return {}

    def clear_redis_roles_cache(self, tenant_id: str | None = None) -> bool:
        """Clear roles from Redis hash for specific tenant or all tenants"""
        try:
            if tenant_id:
                # Clear for specific tenant
                self.role_scopes.clear(tenant_id)
                logger.debug(f"Cleared Redis roles cache for tenant: {tenant_id}")
            else:
                # Clear for all tenants
                tenants = self.get_all_tenants()
                for tenant in tenants:
                    t_name = tenant.get("tenant_name")
                    if t_name:
                        self.role_scopes.clear(t_name)
                logger.debug("Cleared Redis roles cache for all tenants")

            return True
        except Exception as e:
            logger.error(f"Error clearing Redis roles cache: {e}")
            return False

    def list_all_roles(self) -> list[dict[str, Any]]:
        """List all roles from PostgreSQL (roles table)."""
        try:
            with self._transaction() as session:
                return RoleRepository(session).list_all_roles()
        except Exception as e:
            logger.error(f"Error listing roles: {e}")
            return []
