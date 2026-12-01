"""
Role repository: upsert and list roles in PostgreSQL (sync).

Used by RolesSeeder instead of DynamoDB ACL Role Mapping table.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select

from libs.database.sync_models import Role, Tenant
from libs.database.sync_session import SyncSessionLocal


def upsert_role(
    tenant_id_pg: uuid.UUID,
    role_name: str,
    display_name: str,
    allowed_scopes: list[str] | None = None,
    creator: str | None = None,
    update_existing: bool = True,
) -> dict[str, Any] | None:
    """
    Create or update a role by (tenant_id, role_name). Commits inside.

    Args:
        update_existing: If False, will not overwrite existing roles (preserves SQL as source of truth)

    Returns:
        Dict with "role_name" and "allowedScopes" from actual DB record, or None on error.
    """
    session = SyncSessionLocal()
    try:
        existing = (
            session.query(Role)
            .filter(
                Role.tenant_id == tenant_id_pg,
                Role.role_name == role_name,
            )
            .first()
        )
        scopes = allowed_scopes or []
        if existing:
            if update_existing:
                # Update existing role with new values
                existing.display_name = display_name
                existing.allowed_scopes = scopes if scopes else None
                existing.creator = creator
                session.commit()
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
        session.add(role)
        session.commit()
        return {"role_name": role_name, "allowedScopes": scopes}
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_roles_by_tenant(tenant_id_pg: uuid.UUID) -> list[dict[str, Any]]:
    """
    Get all roles for a specific tenant from PostgreSQL.

    Returns:
        List of dicts with role_name, displayName, allowedScopes.
    """
    session = SyncSessionLocal()
    try:
        roles = session.query(Role).filter(Role.tenant_id == tenant_id_pg).all()
        return [
            {
                "role_name": r.role_name,
                "displayName": r.display_name,
                "allowedScopes": r.allowed_scopes or [],
                "creator": r.creator,
            }
            for r in roles
        ]
    finally:
        session.close()


def list_all_roles() -> list[dict[str, Any]]:
    """
    List all roles from PostgreSQL with tenant_name string (join Tenant).

    Returns:
        List of dicts with tenant_name (str), role_name, displayName, allowedScopes,
        for compatibility with previous DynamoDB list shape.
    """
    session = SyncSessionLocal()
    try:
        result = session.execute(
            select(Role, Tenant.tenant_name).join(Tenant, Role.tenant_id == Tenant.id)
        )
        rows = result.all()
        return [
            {
                "role": f"{tenant_name_str}:{r.role_name}",
                "tenant_name": tenant_name_str,
                "role_name": r.role_name,
                "displayName": r.display_name,
                "allowedScopes": r.allowed_scopes or [],
                "creator": r.creator,
            }
            for r, tenant_name_str in rows
        ]
    finally:
        session.close()
