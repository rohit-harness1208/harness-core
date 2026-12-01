"""Read the ``tenants`` table.

Sync methods need a ``Session`` and the ``*_async`` ones an ``AsyncSession``.
"""

from __future__ import annotations

import uuid

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from control_plane.database.models.tenancy import Tenant


def id_by_name_query(tenant_name: str) -> Select:
    return select(Tenant.id).where(Tenant.tenant_name == tenant_name)


def name_by_id_query(tenant_id: uuid.UUID) -> Select:
    return select(Tenant.tenant_name).where(Tenant.id == tenant_id)


class TenantRepository:
    def __init__(self, session: Session | AsyncSession) -> None:
        self._session = session

    def list_all(self) -> list[dict]:
        """Every tenant as ``{"id": UUID, "tenant_name": str}``."""
        tenants = self._session.execute(select(Tenant)).scalars().all()
        return [{"id": t.id, "tenant_name": t.tenant_name} for t in tenants]

    def get_id_by_name(self, tenant_name: str) -> uuid.UUID | None:
        """The tenant's id; ``tenant_name`` must already be canonical.

        Callers normalise it first (``TenantContext.canonical``); an empty
        name gives ``None`` without a query.
        """
        if not tenant_name:
            return None
        return self._session.execute(id_by_name_query(tenant_name)).scalar_one_or_none()

    async def get_id_by_name_async(self, tenant_name: str) -> uuid.UUID | None:
        if not tenant_name:
            return None
        result = await self._session.execute(id_by_name_query(tenant_name))
        return result.scalar_one_or_none()

    def get_name_by_id(self, tenant_id: uuid.UUID) -> str | None:
        """The tenant's name, or ``None`` if no tenant has this id.

        For tables owned elsewhere that keep only ``tenant_id`` (auth's
        users and roles), in place of joining ``tenants``.
        """
        return self._session.execute(name_by_id_query(tenant_id)).scalar_one_or_none()

    async def get_name_by_id_async(self, tenant_id: uuid.UUID) -> str | None:
        result = await self._session.execute(name_by_id_query(tenant_id))
        return result.scalar_one_or_none()

    def find_id_by_name(self, tenant_name: str) -> uuid.UUID | None:
        """The tenant's id, read as user management's ``get_tenant_by_name``
        read the row (copied from ``admin/services/user_management_service``:
        the whole row, ``scalar_one_or_none``, so duplicate names raise)."""
        tenant = self._session.execute(
            select(Tenant).where(Tenant.tenant_name == tenant_name)
        ).scalar_one_or_none()
        return tenant.id if tenant else None

    def reload_id(self, tenant_id: uuid.UUID) -> uuid.UUID:
        """The tenant row read again by id (``session.get``), as user
        management's expired ``tenant.id`` was after its commit; raises when
        the row is gone."""
        return self._session.get(Tenant, tenant_id).id
