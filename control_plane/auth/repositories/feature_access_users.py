"""Feature access reads of the shared identity tables (``users`` ⋈ ``roles``
⋈ ``tenants`` ⋈ ``persona_mapping``/``personas``), read-only. Those tables key
on the ``tenants.id`` UUID, so every query joins ``tenants`` on
``lower(tenant_name)``.

Copied from ``libs/database/feature_access_user_repository.py`` (the users
queries; ``persona_codes`` / ``sub_ta_values`` read only tenancy's tables and
are in ``tenancy/repositories/feature_access.py``). Tenancy's ``tenants``,
``personas`` and ``persona_mapping`` are read through stand-ins with the
models' column types, so the SQL is the same; ``_outerjoin_persona`` is the
old ``libs.database.user_repository`` join, copied.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional, Sequence

from sqlalchemy import String, and_, func, or_, select
from sqlalchemy import column as sa_column
from sqlalchemy import table as sa_table
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.domain.feature_access.evaluator import UserContext
from control_plane.database.models.auth import Role, User
from control_plane.database.stand_ins import ModelLike

_tenants = sa_table(
    "tenants",
    sa_column("id", UUID(as_uuid=True)),
    sa_column("tenant_name", String(100)),
)
Tenant = ModelLike(_tenants)
Persona = ModelLike(
    sa_table(
        "personas",
        sa_column("id", UUID(as_uuid=True)),
        sa_column("tenant_id", UUID(as_uuid=True)),
        sa_column("persona_code", String(100)),
    )
)
PersonaMapping = ModelLike(
    sa_table(
        "persona_mapping",
        sa_column("tenant_id", UUID(as_uuid=True)),
        sa_column("user_id", UUID(as_uuid=True)),
        sa_column("persona_id", UUID(as_uuid=True)),
        sa_column("sub_tas", ARRAY(String(100))),
    )
)


def _persona_mapping_join_condition():
    return and_(
        PersonaMapping.tenant_id == User.tenant_id,
        PersonaMapping.user_id == User.id,
    )


def _outerjoin_persona(q):
    return q.outerjoin(
        PersonaMapping,
        _persona_mapping_join_condition(),
    ).outerjoin(Persona, Persona.id == PersonaMapping.persona_id)


ACTIVE_USER_STATUSES = ("active", "invited")


def escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def tenant_match(tenant: str):
    return func.lower(Tenant.tenant_name) == tenant


class FeatureAccessUserQueries:
    def _users_query(self, tenant: str):
        persona = func.lower(func.coalesce(Persona.persona_code, User.persona))
        q = (
            select(
                User.id,
                User.email_id,
                User.first_name,
                User.last_name,
                Role.role_name,
                persona.label("persona"),
                PersonaMapping.sub_tas,
            )
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(Role, User.role_id == Role.id)
            .where(tenant_match(tenant), User.status.in_(ACTIVE_USER_STATUSES))
        )
        # Same users ⋈ persona_mapping ⋈ personas join the ACL lookups use.
        return _outerjoin_persona(q)

    @staticmethod
    def _to_contexts(rows: Sequence[Any], tenant: str) -> list[UserContext]:
        seen: dict[uuid.UUID, UserContext] = {}
        for uid, email, first, last, role, persona, sub_tas in rows:
            if uid in seen:  # more than one persona_mapping row: first wins
                continue
            name = " ".join(p for p in (first, last) if p) or None
            seen[uid] = UserContext(
                user_id=str(uid),
                email=(email or "").strip().lower(),
                tenant_id=tenant,
                role=role,
                persona=persona,
                sub_ta=tuple(str(t).strip().lower() for t in (sub_tas or []) if t),
                name=name,
            )
        return list(seen.values())

    async def list_tenant_users(
        self, s: AsyncSession, tenant: str
    ) -> list[UserContext]:
        """Every active user of the tenant — the population user_count and
        "who gets it" are evaluated over. One query; size = tenant roster."""
        q = self._users_query(tenant).order_by(User.email_id, User.id)
        return self._to_contexts((await s.execute(q)).all(), tenant)

    async def users_by_identity(
        self, s: AsyncSession, tenant: str, identified_by: str, values: Sequence[str]
    ) -> list[UserContext]:
        values = list(values)
        if not values:
            return []
        q = self._users_query(tenant)
        if identified_by == "email":
            q = q.where(func.lower(User.email_id).in_(values))
        else:
            q = q.where(User.id.in_([uuid.UUID(v) for v in values]))
        return self._to_contexts((await s.execute(q)).all(), tenant)

    async def find_user(
        self,
        s: AsyncSession,
        tenant: str,
        *,
        email: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Optional[UserContext]:
        if user_id:
            found = await self.users_by_identity(s, tenant, "user_id", [user_id])
        elif email:
            found = await self.users_by_identity(s, tenant, "email", [email.lower()])
        else:
            return None
        return found[0] if found else None

    async def search_users(
        self, s: AsyncSession, tenant: str, q_text: str, limit: int
    ) -> list[UserContext]:
        """Every whitespace token must match one of name, email, persona or a
        sub-TA (so "lung msl" finds lung MSLs)."""
        q = self._users_query(tenant)
        haystacks = (
            User.email_id,
            User.first_name,
            User.last_name,
            Persona.persona_code,
            User.persona,
            func.array_to_string(PersonaMapping.sub_tas, " "),
        )
        for token in q_text.split():
            pat = f"%{escape_like(token)}%"
            q = q.where(or_(*(h.ilike(pat, escape="\\") for h in haystacks)))
        q = q.order_by(User.email_id, User.id).limit(limit)
        return self._to_contexts((await s.execute(q)).all(), tenant)
