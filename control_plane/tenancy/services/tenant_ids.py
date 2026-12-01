"""A tenant's ``tenants.id`` from its name or alias, in its own transaction.

Copied from ``libs.database.tenant_repository.get_tenant_id_by_name``. Changes:
the alias is resolved with ``resolve_client_alias`` (the old
``registry.resolve_tenant_alias``: any client's alias, other names stripped and
lowercased) and the row is read with ``TenantRepository`` in a
``transaction()`` (the old function opened and closed its own session; the
read is the same ``SELECT tenants.id ... WHERE tenant_name = :name``, and the
read-only transaction commits instead of rolling back on close).
"""

from __future__ import annotations

import uuid

from control_plane.database import engine
from control_plane.tenancy.repositories.tenants import TenantRepository
from control_plane.tenancy.services.extensions import resolve_client_alias


def get_tenant_id_by_name(tenant_name: str) -> uuid.UUID | None:
    normalized_name = resolve_client_alias(tenant_name)
    if not normalized_name:
        return None

    with engine.transaction() as session:
        return TenantRepository(session).get_id_by_name(normalized_name)


__all__ = ["get_tenant_id_by_name"]
