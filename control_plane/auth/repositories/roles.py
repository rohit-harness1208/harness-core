"""Create, update and list rows of the ``roles`` table.

Copied from ``libs.database.role_repository`` (used by the role seeder).
Writes are flushed, not committed: the caller's transaction commits, and an
error propagates (the old code rolled back and re-raised). ``list_all_roles``
reads tenant names from tenancy's repository instead of joining ``tenants``.

Methods need a sync ``Session``, as before.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from control_plane.database.models.auth import Role
from control_plane.tenancy.repositories.tenants import TenantRepository


def role_query(tenant_id_pg: uuid.UUID, role_name: str) -> Select:
    return (
        select(Role)
        .where(Role.tenant_id == tenant_id_pg, Role.role_name == role_name)
        .limit(1)
    )


def tenant_roles_query(tenant_id_pg: uuid.UUID) -> Select:
    return select(Role).where(Role.tenant_id == tenant_id_pg)


class RoleRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def upsert_role(
        self,
        tenant_id_pg: uuid.UUID,
        role_name: str,
        display_name: str,
        allowed_scopes: list[str] | None = None,
        creator: str | None = None,
        update_existing: bool = True,
    ) -> dict[str, Any] | None:
        """
        Create or update a role by (tenant_id, role_name).

        Args:
            update_existing: If False, will not overwrite existing roles (preserves SQL as source of truth)

        Returns:
            Dict with "role_name" and "allowedScopes" from actual DB record.
        """
        existing = (
            self._session.execute(role_query(tenant_id_pg, role_name)).scalars().first()
        )
        scopes = allowed_scopes or []
        if existing:
            if update_existing:
                # Update existing role with new values
                existing.display_name = display_name
                existing.allowed_scopes = scopes if scopes else None
                existing.creator = creator
                self._session.flush()
                return {"role_name": role_name, "allowedScopes": scopes}
            else:
                # Return existing role data from SQL without overwriting
                return {
                    "role_name": existing.role_name,
                    "allowedScopes": existing.allowed_scopes or [],
                    "display_name": existing.display_name,
                }
        role = Role(
            tenant_id=tenant_id_pg,
            role_name=role_name,
            display_name=display_name,
            allowed_scopes=scopes if scopes else None,
            creator=creator,
        )
        self._session.add(role)
        self._session.flush()
        return {"role_name": role_name, "allowedScopes": scopes}

    def get_roles_by_tenant(self, tenant_id_pg: uuid.UUID) -> list[dict[str, Any]]:
        """All roles of a tenant as dicts with role_name, displayName, allowedScopes."""
        roles = self._session.execute(tenant_roles_query(tenant_id_pg)).scalars().all()
        return [
            {
                "role_name": r.role_name,
                "displayName": r.display_name,
                "allowedScopes": r.allowed_scopes or [],
                "creator": r.creator,
            }
            for r in roles
        ]

    def list_all_roles(self) -> list[dict[str, Any]]:
        """
        Every role with its tenant_name (roles of an unknown tenant are left
        out, as the old inner join did), in the old DynamoDB list shape.
        """
        names = {
            t["id"]: t["tenant_name"]
            for t in TenantRepository(self._session).list_all()
        }
        roles = self._session.execute(select(Role)).scalars().all()
        return [
            {
                "role": f"{names[r.tenant_id]}:{r.role_name}",
                "tenant_name": names[r.tenant_id],
                "role_name": r.role_name,
                "displayName": r.display_name,
                "allowedScopes": r.allowed_scopes or [],
                "creator": r.creator,
            }
            for r in roles
            if r.tenant_id in names
        ]

    # ---------- user management (copied from admin/services/user_management_service) ----------

    def find_by_name(self, tenant_id: uuid.UUID, role_name: str) -> Role | None:
        """``get_role_by_name`` (``scalar_one_or_none``)."""
        return self._session.execute(
            select(Role).where(
                Role.tenant_id == tenant_id,
                Role.role_name == role_name,
            )
        ).scalar_one_or_none()

    def list_by_tenant(self, tenant_id: uuid.UUID) -> list[Role]:
        """Every role row of the tenant (``get_roles_for_tenant``'s query)."""
        return list(
            self._session.execute(select(Role).where(Role.tenant_id == tenant_id))
            .scalars()
            .all()
        )

    def get(self, role_id: uuid.UUID) -> Role | None:
        """``session.get(Role, role_id)``."""
        return self._session.get(Role, role_id)
