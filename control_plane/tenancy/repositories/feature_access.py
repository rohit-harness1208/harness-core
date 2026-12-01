"""Feature access ``feature_access_features`` / ``feature_access_user_groups``
reads and writes. Rows key on the tenant KEY string and are soft-deleted:
every read filters ``tenant_id`` and ``deleted_at IS NULL``.

Copied from ``libs/database/feature_access_flag_repository.py`` plus the
tenant lookup of ``libs/database/feature_access_repository.py``. Changes:
``groups_containing`` returns the ``(id, name, identified_by)`` rows and auth
builds its ``GroupDef`` from them (tenancy holds no feature-access decision
types); new rows are built here (``new_feature`` / ``new_group``) as only the
owner imports the models. Queries unchanged. Every method takes the caller's
session, so one auth service call stays one transaction.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional, Sequence

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.database.models.tenancy import (
    FeatureAccessFeature,
    FeatureAccessUserGroup,
    Persona,
    PersonaMapping,
    Tenant,
)


def escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def tenant_match(tenant: str):
    return func.lower(Tenant.tenant_name) == tenant


class FeatureAccessFlagQueries:
    def _active_features(self, tenant: str):
        return select(FeatureAccessFeature).where(
            FeatureAccessFeature.tenant_id == tenant,
            FeatureAccessFeature.deleted_at.is_(None),
        )

    async def list_active_features(
        self, s: AsyncSession, tenant: str
    ) -> list[FeatureAccessFeature]:
        q = self._active_features(tenant).order_by(FeatureAccessFeature.feature_key)
        return list((await s.execute(q)).scalars())

    async def page_features(
        self,
        s: AsyncSession,
        tenant: str,
        *,
        search: Optional[str],
        is_enabled: Optional[bool],
        offset: int,
        limit: int,
    ) -> tuple[list[FeatureAccessFeature], int]:
        q = self._active_features(tenant)
        if search:
            pat = f"%{escape_like(search)}%"
            q = q.where(
                or_(
                    FeatureAccessFeature.feature_key.ilike(pat, escape="\\"),
                    FeatureAccessFeature.name.ilike(pat, escape="\\"),
                    FeatureAccessFeature.description.ilike(pat, escape="\\"),
                )
            )
        if is_enabled is not None:
            q = q.where(FeatureAccessFeature.is_enabled.is_(is_enabled))
        total = (
            await s.execute(select(func.count()).select_from(q.subquery()))
        ).scalar_one()
        rows = (
            await s.execute(
                q.order_by(FeatureAccessFeature.feature_key).offset(offset).limit(limit)
            )
        ).scalars()
        return list(rows), int(total)

    async def get_feature(
        self, s: AsyncSession, tenant: str, feature_key: str, *, lock: bool = False
    ) -> Optional[FeatureAccessFeature]:
        q = self._active_features(tenant).where(
            FeatureAccessFeature.feature_key == feature_key
        )
        if lock:
            q = q.with_for_update()
        return (await s.execute(q)).scalar_one_or_none()

    async def features_using_groups(
        self, s: AsyncSession, tenant: str, group_ids: Sequence[uuid.UUID]
    ) -> list[FeatureAccessFeature]:
        """Active features referencing any of ``group_ids`` (GIN ``&&``)."""
        if not group_ids:
            return []
        q = (
            self._active_features(tenant)
            .where(FeatureAccessFeature.group_ids.overlap(list(group_ids)))
            .order_by(FeatureAccessFeature.feature_key)
        )
        return list((await s.execute(q)).scalars())

    async def add(self, s: AsyncSession, row: Any) -> None:
        s.add(row)
        await s.flush()

    def _active_groups(self, tenant: str):
        return select(FeatureAccessUserGroup).where(
            FeatureAccessUserGroup.tenant_id == tenant,
            FeatureAccessUserGroup.deleted_at.is_(None),
        )

    async def groups_by_ids(
        self,
        s: AsyncSession,
        tenant: str,
        group_ids: Sequence[uuid.UUID],
        *,
        lock_shared: bool = False,
    ) -> list[FeatureAccessUserGroup]:
        """Active same-tenant groups among ``group_ids``. ``lock_shared`` takes
        FOR SHARE so a concurrent group delete can't slip in between this
        check and the feature write that references the group."""
        if not group_ids:
            return []
        q = self._active_groups(tenant).where(
            FeatureAccessUserGroup.id.in_(list(group_ids))
        )
        if lock_shared:
            q = q.with_for_update(read=True)
        return list((await s.execute(q)).scalars())

    async def groups_containing(
        self, s: AsyncSession, tenant: str, values: Sequence[str]
    ) -> list[tuple]:
        """Active groups having any of ``values`` as a member (GIN ``&&``).
        Only these matter when evaluating one user, so full member arrays of
        every other group never leave the database."""
        values = [v for v in values if v]
        if not values:
            return []
        # ``members`` is just the values asked about — enough to decide
        # membership for this user, without shipping the whole array.
        q = select(
            FeatureAccessUserGroup.id,
            FeatureAccessUserGroup.name,
            FeatureAccessUserGroup.identified_by,
        ).where(
            FeatureAccessUserGroup.tenant_id == tenant,
            FeatureAccessUserGroup.deleted_at.is_(None),
            FeatureAccessUserGroup.identifier_value.overlap(list(values)),
        )
        # (id, name, identified_by); auth builds GroupDef(members=values).
        return list((await s.execute(q)).all())

    async def page_groups(
        self, s: AsyncSession, tenant: str, *, offset: int, limit: int
    ) -> tuple[list[FeatureAccessUserGroup], int]:
        q = self._active_groups(tenant)
        total = (
            await s.execute(select(func.count()).select_from(q.subquery()))
        ).scalar_one()
        rows = (
            await s.execute(
                q.order_by(FeatureAccessUserGroup.name).offset(offset).limit(limit)
            )
        ).scalars()
        return list(rows), int(total)

    async def get_group(
        self, s: AsyncSession, tenant: str, group_id: uuid.UUID, *, lock: bool = False
    ) -> Optional[FeatureAccessUserGroup]:
        q = self._active_groups(tenant).where(FeatureAccessUserGroup.id == group_id)
        if lock:
            q = q.with_for_update()
        return (await s.execute(q)).scalar_one_or_none()

    async def group_name_taken(
        self,
        s: AsyncSession,
        tenant: str,
        name: str,
        exclude_id: Optional[uuid.UUID] = None,
    ) -> bool:
        q = self._active_groups(tenant).where(FeatureAccessUserGroup.name == name)
        if exclude_id is not None:
            q = q.where(FeatureAccessUserGroup.id != exclude_id)
        return (await s.execute(q.limit(1))).first() is not None

    # ---------- tenants (feature_access_repository.tenant_uuid) ----------

    async def tenant_uuid(self, s: AsyncSession, tenant: str) -> Optional[uuid.UUID]:
        return (
            await s.execute(select(Tenant.id).where(tenant_match(tenant)).limit(1))
        ).scalar_one_or_none()

    # ---------- rule-schema values (feature_access_user_repository) ----------

    async def persona_codes(self, s: AsyncSession, tenant: str) -> list[str]:
        q = (
            select(Persona.persona_code)
            .join(Tenant, Persona.tenant_id == Tenant.id)
            .where(tenant_match(tenant))
        )
        return [r for (r,) in (await s.execute(q)).all() if r]

    async def sub_ta_values(self, s: AsyncSession, tenant: str) -> list[str]:
        sub = func.unnest(PersonaMapping.sub_tas).label("sub_ta")
        q = (
            select(sub)
            .join(Tenant, PersonaMapping.tenant_id == Tenant.id)
            .where(tenant_match(tenant))
            .distinct()
        )
        return [r for (r,) in (await s.execute(q)).all() if r]

    # ---------- new rows (the services built the models) ----------

    @staticmethod
    def new_feature(**fields: Any) -> FeatureAccessFeature:
        return FeatureAccessFeature(**fields)

    @staticmethod
    def new_group(**fields: Any) -> FeatureAccessUserGroup:
        return FeatureAccessUserGroup(**fields)
