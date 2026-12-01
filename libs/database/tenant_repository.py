"""
Tenant repository: read tenants from PostgreSQL (sync).

Used by RolesSeeder and PersonaCacheService instead of DynamoDB tenants table.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select

from libs.database.sync_models import Tenant
from libs.database.sync_session import SyncSessionLocal
from libs.tenant_contract.registry import resolve_tenant_alias


def normalize_tenant_name(tenant_name: str) -> str:
    return resolve_tenant_alias(tenant_name)


def get_all_tenants() -> list[dict[str, Any]]:
    """
    Return all tenants from PostgreSQL.

    Returns:
        List of dicts with "id" (UUID), "tenant_name" (str).
        "id" is the Postgres tenant UUID for FK use (e.g. roles.tenant_id).
    """
    session = SyncSessionLocal()
    try:
        result = session.execute(select(Tenant))
        tenants = result.scalars().all()
        return [{"id": t.id, "tenant_name": t.tenant_name} for t in tenants]
    finally:
        session.close()


def get_tenant_id_by_name(tenant_name: str) -> uuid.UUID | None:
    normalized_name = normalize_tenant_name(tenant_name)
    if not normalized_name:
        return None

    session = SyncSessionLocal()
    try:
        result = session.execute(
            select(Tenant.id).where(Tenant.tenant_name == normalized_name)
        )
        return result.scalar_one_or_none()
    finally:
        session.close()
