"""Feature access reads/writes (``feature_access_features``,
``feature_access_user_groups``) plus its audit feed in the shared
``user_management_audit_trail`` table.

Async (``AsyncSessionLocal``), 2.0-style ORM. Every method takes the session,
so one service call runs in one transaction: a change and its audit row
commit or roll back together.

Tenant conventions (getting one wrong silently returns nothing):

- feature/group rows key on the tenant KEY string (``tenants.tenant_name``,
  lowercased — what ``admin_gate.require_tenant`` returns);
- ``users`` / ``personas`` / ``persona_mapping`` / the audit table key on the
  ``tenants.id`` UUID, so they join through ``tenants`` on
  ``lower(tenant_name)``.

Queries are split by table: ``feature_access_flag_repository`` (features,
groups), ``feature_access_user_repository`` (identity tables, read-only),
``feature_access_audit_repository`` (audit feed + field mapping).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from libs.database.feature_access_audit_repository import (  # noqa: F401
    AUDIT_EVENT_PREDICATE,
    AUDIT_EVENT_PREFIX,
    FeatureAccessAuditQueries,
)
from libs.database.feature_access_flag_repository import FeatureAccessFlagQueries
from libs.database.feature_access_user_repository import (  # noqa: F401
    ACTIVE_USER_STATUSES,
    FeatureAccessUserQueries,
    tenant_match,
)
from libs.database.sync_models import (
    Tenant,
)
from libs.database.sync_session import AsyncSessionLocal


class FeatureAccessRepository(
    FeatureAccessFlagQueries, FeatureAccessUserQueries, FeatureAccessAuditQueries
):
    """The one repository the feature access services use; queries live in
    the ``feature_access_{flag,user,audit}_repository`` modules."""

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[AsyncSession]:
        async with AsyncSessionLocal() as session:
            async with session.begin():
                yield session

    # ---------- tenants ----------

    async def tenant_uuid(self, s: AsyncSession, tenant: str) -> Optional[uuid.UUID]:
        return (
            await s.execute(select(Tenant.id).where(tenant_match(tenant)).limit(1))
        ).scalar_one_or_none()
