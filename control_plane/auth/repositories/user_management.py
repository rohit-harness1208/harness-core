"""The ``users`` reads and writes of admin user management.

Copied from ``admin/services/user_management_service.py`` (its queries,
unchanged). The roles are auth's; the tenant, personas and persona mappings
are tenancy's (read through stand-ins here, written through tenancy's
``PersonaRepository``). Nothing here commits: the service's ``transaction()``
does.
"""

from __future__ import annotations

import uuid
from typing import Optional

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from control_plane.auth.repositories._tables import Persona, PersonaMapping
from control_plane.database.models.auth import Role, User


class UserManagementRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def list_for_tenant(
        self, tenant_id: uuid.UUID, visible: Optional[frozenset[str]]
    ) -> list:
        """``(User, role_name, role_display_name, persona_code)`` rows, newest
        first; only roles in ``visible`` unless it is ``None``."""
        query = (
            select(User, Role.role_name, Role.display_name, Persona.persona_code)
            .join(Role, User.role_id == Role.id)
            .outerjoin(
                PersonaMapping,
                and_(
                    PersonaMapping.tenant_id == User.tenant_id,
                    PersonaMapping.user_id == User.id,
                ),
            )
            .outerjoin(Persona, Persona.id == PersonaMapping.persona_id)
            .where(User.tenant_id == tenant_id)
        )
        if visible is not None:
            query = query.where(Role.role_name.in_(visible))
        return self._session.execute(query.order_by(User.created_at.desc())).all()

    def find_by_provider_user_id(
        self, tenant_id: uuid.UUID, provider_user_id: str
    ) -> User | None:
        """Create's duplicate check: the id stripped, compared in lower case."""
        return self._session.execute(
            select(User).where(
                User.tenant_id == tenant_id,
                func.lower(User.provider_user_id) == provider_user_id.strip().lower(),
            )
        ).scalar_one_or_none()

    def find_other_by_provider_user_id(
        self, tenant_id: uuid.UUID, provider_user_id: str, user_id: uuid.UUID
    ) -> User | None:
        """Update's duplicate check (``provider_user_id`` already stripped)."""
        return self._session.execute(
            select(User).where(
                User.tenant_id == tenant_id,
                func.lower(User.provider_user_id) == provider_user_id.lower(),
                User.id != user_id,
            )
        ).scalar_one_or_none()

    def find_by_email(self, email_id: str) -> User | None:
        """Create's duplicate check, every tenant (``email_id`` normalized)."""
        return self._session.execute(
            select(User).where(func.lower(User.email_id) == email_id)
        ).scalar_one_or_none()

    def find_other_by_email(self, email_id: str, user_id: uuid.UUID) -> User | None:
        """Update's duplicate check, every tenant."""
        return self._session.execute(
            select(User).where(
                func.lower(User.email_id) == email_id,
                User.id != user_id,
            )
        ).scalar_one_or_none()

    def get(self, user_id: uuid.UUID) -> User | None:
        """``session.get(User, user_id)``."""
        return self._session.get(User, user_id)

    def add(self, user: User) -> User:
        """Add and flush (the old ``session.add`` + ``session.flush``)."""
        self._session.add(user)
        self._session.flush()
        return user

    def new(self, **fields) -> User:
        """An unsaved ``User`` row."""
        return User(**fields)

    def delete(self, user: User) -> None:
        self._session.delete(user)

    def flush(self) -> None:
        self._session.flush()
