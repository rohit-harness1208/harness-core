"""Feature access reads/writes (``feature_access_features``,
``feature_access_user_groups``) plus its audit feed in the shared
``user_management_audit_trail`` table.

Async, 2.0-style ORM. Every method takes the session, so one service call runs
in one transaction: a change and its audit row commit or roll back together.

Tenant conventions (getting one wrong silently returns nothing):

- feature/group rows key on the tenant KEY string (``tenants.tenant_name``,
  lowercased — what ``require_tenant`` returns);
- ``users`` / ``personas`` / ``persona_mapping`` / the audit table key on the
  ``tenants.id`` UUID, so they join through ``tenants`` on
  ``lower(tenant_name)``.

Copied from ``libs/database/feature_access_repository.py``. The queries are
split by owner: tenancy's ``FeatureAccessFlagQueries`` (features, groups, the
tenant id, the rule-schema values), auth's ``FeatureAccessUserQueries`` (the
users) and ``FeatureAccessAuditQueries`` (the audit feed). ``transaction`` is
``async_transaction()`` (the old ``AsyncSessionLocal()`` + ``begin()``).
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import AsyncIterator

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.domain.feature_access.errors import DuplicateRow
from control_plane.auth.domain.feature_access.evaluator import GroupDef
from control_plane.auth.repositories.feature_access_audit import (  # noqa: F401
    AUDIT_EVENT_PREDICATE,
    AUDIT_EVENT_PREFIX,
    FeatureAccessAuditQueries,
)
from control_plane.auth.repositories.feature_access_users import (  # noqa: F401
    ACTIVE_USER_STATUSES,
    FeatureAccessUserQueries,
)
from control_plane.database.engine import async_transaction
from control_plane.tenancy.repositories.feature_access import (
    FeatureAccessFlagQueries,
)


class FeatureAccessRepository(
    FeatureAccessFlagQueries, FeatureAccessUserQueries, FeatureAccessAuditQueries
):
    """The one repository the feature access services use."""

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[AsyncSession]:
        """One transaction; a unique-constraint failure (at a flush or the
        commit) is ``DuplicateRow``, the ``IntegrityError`` the services
        caught."""
        try:
            async with async_transaction() as session:
                yield session
        except IntegrityError as exc:
            raise DuplicateRow(str(exc)) from exc

    async def groups_containing(
        self, s: AsyncSession, tenant: str, values: Sequence[str]
    ) -> list[GroupDef]:
        """Active groups having any of ``values`` as a member (GIN ``&&``).
        Only these matter when evaluating one user, so full member arrays of
        every other group never leave the database."""
        values = [v for v in values if v]
        rows = await super().groups_containing(s, tenant, values)
        # ``members`` is just the values asked about — enough to decide
        # membership for this user, without shipping the whole array.
        return [
            GroupDef(
                id=gid,
                name=name,
                identified_by=identified_by,
                members=frozenset(values),
            )
            for gid, name, identified_by in rows
        ]
