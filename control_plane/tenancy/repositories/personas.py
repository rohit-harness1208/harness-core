"""Read the ``personas`` and ``persona_mapping`` tables.

Users are referred to by ``users.id``: the users table belongs to auth, so
looking a user up by provider id happens there first.
"""

from __future__ import annotations

import uuid

from sqlalchemy import Select, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from control_plane.database.models.tenancy import Persona as PersonaRow
from control_plane.database.models.tenancy import PersonaMapping
from control_plane.tenancy.domain.personas import Persona, PersonaAssignment


def personas_query(tenant_id: uuid.UUID) -> Select:
    return (
        select(PersonaRow)
        .where(PersonaRow.tenant_id == tenant_id)
        .order_by(PersonaRow.persona_code)
    )


def by_code_query(tenant_id: uuid.UUID, persona_code: str) -> Select:
    return select(PersonaRow).where(
        PersonaRow.tenant_id == tenant_id,
        func.lower(PersonaRow.persona_code) == persona_code.lower(),
    )


def assignment_query(tenant_id: uuid.UUID, user_id: uuid.UUID) -> Select:
    return (
        select(PersonaMapping, PersonaRow.persona_code)
        .join(PersonaRow, PersonaRow.id == PersonaMapping.persona_id)
        .where(
            PersonaMapping.tenant_id == tenant_id,
            PersonaMapping.user_id == user_id,
        )
    )


def users_with_persona_query(tenant_id: uuid.UUID, persona_code: str) -> Select:
    """``(users.id, persona_code)`` of each mapping to the persona, any case.

    One row per mapping, as the old join of users to persona_mapping gave.
    """
    return (
        select(PersonaMapping.user_id, PersonaRow.persona_code)
        .join(PersonaRow, PersonaRow.id == PersonaMapping.persona_id)
        .where(
            PersonaMapping.tenant_id == tenant_id,
            func.lower(PersonaRow.persona_code) == persona_code.lower(),
        )
    )


def _assignment(mapping: PersonaMapping, persona_code: str) -> PersonaAssignment:
    return PersonaAssignment(
        tenant_id=mapping.tenant_id,
        user_id=mapping.user_id,
        persona_id=mapping.persona_id,
        persona_code=persona_code,
        product=mapping.product,
        ta=mapping.ta,
        sub_ta=mapping.sub_ta,
        sub_tas=tuple(mapping.sub_tas or ()),
        ecosystem_code=tuple(mapping.ecosystem_code or ()),
        ecosystem_name=tuple(mapping.ecosystem_name or ()),
        assignment_start_date=tuple(mapping.assignment_start_date or ()),
        assignment_end_date=tuple(mapping.assignment_end_date or ()),
    )


class PersonaRepository:
    """Sync methods need a ``Session`` and the ``*_async`` ones an ``AsyncSession``."""

    def __init__(self, session: Session | AsyncSession) -> None:
        self._session = session

    def list_personas(self, tenant_id: uuid.UUID) -> list[Persona]:
        rows = self._session.execute(personas_query(tenant_id)).scalars().all()
        return [Persona.model_validate(row) for row in rows]

    def get_by_code(self, tenant_id: uuid.UUID, persona_code: str) -> Persona | None:
        """The tenant's persona with this code, compared case-insensitively."""
        row = self._session.execute(
            by_code_query(tenant_id, persona_code)
        ).scalar_one_or_none()
        return Persona.model_validate(row) if row else None

    async def get_by_code_async(
        self, tenant_id: uuid.UUID, persona_code: str
    ) -> Persona | None:
        result = await self._session.execute(by_code_query(tenant_id, persona_code))
        row = result.scalar_one_or_none()
        return Persona.model_validate(row) if row else None

    def get_assignment(
        self, tenant_id: uuid.UUID, user_id: uuid.UUID
    ) -> PersonaAssignment | None:
        """The user's persona mapping in this tenant, or ``None``."""
        row = self._session.execute(assignment_query(tenant_id, user_id)).first()
        return _assignment(*row) if row else None

    async def get_assignment_async(
        self, tenant_id: uuid.UUID, user_id: uuid.UUID
    ) -> PersonaAssignment | None:
        result = await self._session.execute(assignment_query(tenant_id, user_id))
        row = result.first()
        return _assignment(*row) if row else None

    def users_with_persona(
        self, tenant_id: uuid.UUID, persona_code: str
    ) -> list[tuple[uuid.UUID, str]]:
        """``(users.id, persona_code)`` for every user mapped to the persona."""
        rows = self._session.execute(
            users_with_persona_query(tenant_id, persona_code)
        ).all()
        return [(user_id, code) for user_id, code in rows]

    async def users_with_persona_async(
        self, tenant_id: uuid.UUID, persona_code: str
    ) -> list[tuple[uuid.UUID, str]]:
        result = await self._session.execute(
            users_with_persona_query(tenant_id, persona_code)
        )
        return [(user_id, code) for user_id, code in result.all()]

    # ---------- user management (copied from admin/services/user_management_service) ----------

    def find_by_code_stripped(
        self, tenant_id: uuid.UUID, persona_code: str
    ) -> Persona | None:
        """``get_persona_by_code``: the code stripped and compared in lower
        case, ``scalar_one_or_none``."""
        row = self._session.execute(
            select(PersonaRow).where(
                PersonaRow.tenant_id == tenant_id,
                func.lower(PersonaRow.persona_code) == persona_code.strip().lower(),
            )
        ).scalar_one_or_none()
        return Persona.model_validate(row) if row else None

    def get_user_persona_code(
        self, tenant_id: uuid.UUID, user_id: uuid.UUID
    ) -> str | None:
        """``get_user_persona_code``: the user's mapped persona code."""
        return self._session.execute(
            select(PersonaRow.persona_code)
            .join(PersonaMapping, PersonaRow.id == PersonaMapping.persona_id)
            .where(
                PersonaMapping.tenant_id == tenant_id,
                PersonaMapping.user_id == user_id,
            )
        ).scalar_one_or_none()

    def set_user_persona_mapping(
        self, tenant_id: uuid.UUID, user_id: uuid.UUID, persona_code: str | None
    ) -> str | None:
        """``set_user_persona_mapping``: map the user to the persona (or drop
        the mapping when ``persona_code`` is empty); ``ValueError`` when the
        tenant has no such persona. Not flushed or committed here."""
        session = self._session
        mapping = session.execute(
            select(PersonaMapping).where(
                PersonaMapping.tenant_id == tenant_id,
                PersonaMapping.user_id == user_id,
            )
        ).scalar_one_or_none()

        if not persona_code:
            if mapping:
                session.delete(mapping)
            return None

        persona = self.find_by_code_stripped(tenant_id, persona_code)
        if not persona:
            raise ValueError(f"Persona '{persona_code}' not found for tenant")

        if mapping:
            mapping.persona_id = persona.id
        else:
            session.add(
                PersonaMapping(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    persona_id=persona.id,
                )
            )
        return persona.persona_code

    def list_codes_and_names(self, tenant_id: uuid.UUID) -> list[dict]:
        """``list_personas_for_tenant``'s query: ``persona_code`` and ``name``,
        by name."""
        rows = self._session.execute(
            text(
                "SELECT persona_code, name FROM personas "
                "WHERE tenant_id = :tid ORDER BY name"
            ),
            {"tid": tenant_id},
        ).fetchall()
        return [{"persona_code": row.persona_code, "name": row.name} for row in rows]
