"""Read and update the ``users`` table: logins, status, role, auto-provisioning.

Copied from the login part of ``libs.database.user_repository``. Each method
gives the same answer as the old function of the same name, bugs included:
lookups are not scoped to a tenant, the first ``active`` row wins, and
``get_by_sub_async`` never fills ``persona``.

The old queries joined ``tenants``, ``persona_mapping`` and ``personas``,
which belong to tenancy. Here the users query joins only ``roles``; the tenant
name and the mapped persona come from tenancy's repositories on the same
session. The answers are the same, the SQL is split into several statements.

Writes no longer commit: they run in a savepoint of the caller's transaction,
so a failure rolls back only this change and returns ``False``/``None`` as
before, and the caller's ``transaction()`` commits.

Sync methods need a ``Session`` and the ``*_async`` ones an ``AsyncSession``.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from control_plane.database.models.auth import Role, User
from control_plane.tenancy.repositories.personas import PersonaRepository
from control_plane.tenancy.repositories.tenants import TenantRepository

logger = logging.getLogger(__name__)


def _row_to_acl_entry_dict(
    user: User,
    tenant_name_str: str,
    role_name: str,
    persona_code: str | None,
) -> dict[str, Any]:
    """Build AclEntry-shaped dict from User + tenant + role + mapped persona."""
    return {
        "id": str(user.id),
        "tenant_name": tenant_name_str,
        "email_id": user.email_id or "",
        "role": role_name,
        "status": user.status,
        "app_access_status": user.app_access_status or user.status,
        "provider_user_id": user.provider_user_id,
        "persona": persona_code,
    }


def _persona_user_dict(
    user: User, role_name: str, tenant_name_str: str, persona_code: str
) -> dict[str, Any]:
    return {
        "provider_user_id": user.provider_user_id,
        "email_id": user.email_id,
        "role": role_name,
        "status": user.status,
        "tenant_name": tenant_name_str,
        "persona": persona_code,
        "first_name": user.first_name,
        "last_name": user.last_name,
    }


def _with_role() -> Select:
    return select(User, Role.role_name).join(Role, User.role_id == Role.id)


def by_provider_user_id_query(provider_user_id: str) -> Select:
    """Case-insensitive on both sides."""
    return _with_role().where(
        func.lower(User.provider_user_id) == func.lower(provider_user_id)
    )


def by_sub_query(sub: str) -> Select:
    return _with_role().where(User.auth_broker_sub == sub)


def by_id_query(user_id: uuid.UUID) -> Select:
    return _with_role().where(User.id == user_id)


def by_email_query(email_lower: str) -> Select:
    return _with_role().where(func.lower(User.email_id) == email_lower)


def by_ids_query(
    tenant_id: uuid.UUID, user_ids: list[uuid.UUID], status: str
) -> Select:
    q = _with_role().where(User.tenant_id == tenant_id, User.id.in_(user_ids))
    if status:
        q = q.where(User.status == status)
    return q


def email_conflict_query(email_lower: str, user_id: uuid.UUID) -> Select:
    return (
        select(User.id)
        .where(func.lower(User.email_id) == email_lower)
        .where(User.id != user_id)
    )


def role_id_query(tenant_id: uuid.UUID, role_name: str) -> Select:
    return select(Role.id).where(
        Role.tenant_id == tenant_id, Role.role_name == role_name
    )


def _prefer_active(rows: list) -> tuple[User, str]:
    """The first ``active`` row, else the first row."""
    for row in rows:
        if row[0].status == "active":
            return row[0], row[1]
    return rows[0][0], rows[0][1]


def _parse_uuid(value: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(value)
    except (ValueError, TypeError):
        return None


class UserRepository:
    def __init__(self, session: Session | AsyncSession) -> None:
        self._session = session

    # ---------- entries (users row + tenant name + role + persona) ----------

    def _entry(self, user: User, role_name: str, with_persona: bool) -> dict:
        tenant_name = TenantRepository(self._session).get_name_by_id(user.tenant_id)
        persona = None
        if with_persona:
            assignment = PersonaRepository(self._session).get_assignment(
                user.tenant_id, user.id
            )
            persona = assignment.persona_code if assignment else None
        return _row_to_acl_entry_dict(user, tenant_name, role_name, persona)

    async def _entry_async(self, user: User, role_name: str, with_persona: bool):
        tenant_name = await TenantRepository(self._session).get_name_by_id_async(
            user.tenant_id
        )
        persona = None
        if with_persona:
            assignment = await PersonaRepository(self._session).get_assignment_async(
                user.tenant_id, user.id
            )
            persona = assignment.persona_code if assignment else None
        return _row_to_acl_entry_dict(user, tenant_name, role_name, persona)

    # ---------- lookups ----------

    def get_by_provider_user_id(self, provider_user_id: str) -> dict[str, Any] | None:
        """ACL entry by provider_user_id (case-insensitive). Prefer active status."""
        if not provider_user_id:
            return None
        rows = self._session.execute(by_provider_user_id_query(provider_user_id)).all()
        if not rows:
            return None
        return self._entry(*_prefer_active(rows), with_persona=True)

    async def get_by_provider_user_id_async(
        self, provider_user_id: str
    ) -> dict[str, Any] | None:
        if not provider_user_id:
            return None
        result = await self._session.execute(
            by_provider_user_id_query(provider_user_id)
        )
        rows = result.all()
        if not rows:
            return None
        return await self._entry_async(*_prefer_active(rows), with_persona=True)

    async def get_by_sub_async(self, sub: str) -> dict[str, Any] | None:
        """ACL entry by auth_broker_sub (Cognito sub or AAD OID).

        Falls back to primary-key UUID lookup so that callers passing the DB
        ``id`` (e.g. the VAPI path where ``user.id`` is used as user_id) also
        resolve. ``persona`` is always ``None`` here, as before.
        """
        if not sub:
            return None

        # 1. Try auth_broker_sub match (works for Cognito sub / AAD OID)
        result = await self._session.execute(by_sub_query(sub))
        rows = result.all()
        if rows:
            return await self._entry_async(*_prefer_active(rows), with_persona=False)

        # 2. Fallback: treat sub as DB primary-key UUID
        uid = _parse_uuid(sub)
        if uid is None:
            return None
        result2 = await self._session.execute(by_id_query(uid))
        rows2 = result2.all()
        if not rows2:
            return None
        return await self._entry_async(*_prefer_active(rows2), with_persona=False)

    async def get_by_email_async(self, email: str) -> dict[str, Any] | None:
        """ACL entry by email_id (case-insensitive). Prefer active status."""
        if not email:
            return None
        email_lower = email.strip().lower()
        result = await self._session.execute(by_email_query(email_lower))
        rows = result.all()
        if not rows:
            return None
        return await self._entry_async(*_prefer_active(rows), with_persona=True)

    async def get_role_by_email_async(self, email: str) -> str | None:
        """Role name for email, or None. Prefer active status."""
        entry = await self.get_by_email_async(email)
        return entry.get("role") if entry else None

    async def get_tenant_and_role_async(
        self, tenant_name: str, role_name: str
    ) -> tuple[uuid.UUID, uuid.UUID] | None:
        """(tenant_id, role_id) for tenant_name + role_name, or None."""
        tenant_id = await TenantRepository(self._session).get_id_by_name_async(
            tenant_name
        )
        if tenant_id is None:
            return None
        result = await self._session.execute(role_id_query(tenant_id, role_name))
        role_id = result.scalar_one_or_none()
        if role_id is None:
            return None
        return (tenant_id, role_id)

    def get_users_by_persona(
        self, tenant_name: str, persona: str, status: str = "active"
    ) -> list[dict[str, Any]]:
        """Users of the tenant mapped to ``persona`` (any case), with ``status``.

        Dict keys: provider_user_id, email_id, role, status, tenant_name,
        persona, first_name, last_name. One dict per persona mapping.
        """
        tenant_id = TenantRepository(self._session).get_id_by_name(tenant_name)
        if tenant_id is None:
            return []
        mapped = PersonaRepository(self._session).users_with_persona(tenant_id, persona)
        if not mapped:
            return []
        rows = self._session.execute(
            by_ids_query(tenant_id, [uid for uid, _ in mapped], status)
        ).all()
        return _persona_users(rows, mapped, tenant_name)

    async def get_users_by_persona_async(
        self, tenant_name: str, persona: str, status: str = "active"
    ) -> list[dict[str, Any]]:
        tenant_id = await TenantRepository(self._session).get_id_by_name_async(
            tenant_name
        )
        if tenant_id is None:
            return []
        mapped = await PersonaRepository(self._session).users_with_persona_async(
            tenant_id, persona
        )
        if not mapped:
            return []
        result = await self._session.execute(
            by_ids_query(tenant_id, [uid for uid, _ in mapped], status)
        )
        return _persona_users(result.all(), mapped, tenant_name)

    # ---------- writes ----------

    def update_on_login(
        self,
        user_id: str,
        app_access_status: str,
        provider_user_id: str | None = None,
        auth_broker_provider: str | None = None,
        auth_broker_sub: str | None = None,
        email_id: str | None = None,
    ) -> bool:
        """
        Update app_access_status (and optionally identity fields) on successful login.
        Called after ACL lookup so the User table stays in sync with resolved identity.
        """
        uid = _parse_uuid(user_id)
        if uid is None:
            return False
        try:
            with self._session.begin_nested():
                user = self._session.get(User, uid)
                if not user:
                    return False
                normalized_email = (
                    email_id.strip().lower() if email_id and email_id.strip() else None
                )
                current_email = (
                    user.email_id.strip().lower()
                    if user.email_id and user.email_id.strip()
                    else None
                )
                user.app_access_status = app_access_status
                if provider_user_id:
                    user.provider_user_id = provider_user_id
                if auth_broker_provider:
                    user.auth_broker_provider = auth_broker_provider
                if auth_broker_sub:
                    user.auth_broker_sub = auth_broker_sub
                if normalized_email and not current_email:
                    email_conflict = self._session.execute(
                        email_conflict_query(normalized_email, user.id)
                    ).first()
                    if not email_conflict:
                        user.email_id = normalized_email
                    else:
                        logger.warning(
                            "Skipping login email backfill for user_id=%s because email_id=%s already exists on another user",
                            user_id,
                            normalized_email,
                        )
                elif (
                    normalized_email
                    and current_email == normalized_email
                    and user.email_id != normalized_email
                ):
                    user.email_id = normalized_email
            return True
        except Exception:
            return False

    async def update_status_async(self, user_id: str, status: str) -> bool:
        """Update user status by id (UUID string). Returns True on success."""
        return await self._update_async(user_id, status=status)

    async def update_role_async(self, user_id: str, new_role_id: uuid.UUID) -> bool:
        """Update a user's role_id FK. Returns True on success."""
        return await self._update_async(user_id, role_id=new_role_id)

    async def deactivate_async(self, user_id: str) -> bool:
        """Set status=inactive, app_access_status=revoked (lazy revocation)."""
        return await self._update_async(
            user_id, status="inactive", app_access_status="revoked"
        )

    async def _update_async(self, user_id: str, **values: Any) -> bool:
        uid = _parse_uuid(user_id)
        if uid is None:
            return False
        try:
            async with self._session.begin_nested():
                user = await self._session.get(User, uid)
                if not user:
                    return False
                for name, value in values.items():
                    setattr(user, name, value)
            return True
        except Exception:
            return False

    async def create_user_if_not_exists_async(
        self,
        tenant_id: uuid.UUID,
        role_id: uuid.UUID,
        provider_user_id: str,
        email: str,
        first_name: str | None = None,
        last_name: str | None = None,
    ) -> dict[str, Any] | None:
        """Auto-provision a user row. If email already exists, return existing ACL-entry dict."""
        try:
            async with self._session.begin_nested():
                if email:
                    existing = await self._session.execute(
                        by_email_query(email.strip().lower())
                    )
                    row = existing.first()
                    if row:
                        return await self._entry_async(
                            row[0], row[1], with_persona=False
                        )

                new_user = User(
                    id=uuid.uuid4(),
                    tenant_id=tenant_id,
                    role_id=role_id,
                    provider_user_id=provider_user_id,
                    email_id=email.strip().lower() if email else None,
                    first_name=first_name,
                    last_name=last_name,
                    status="active",
                    app_access_status="active",
                    auth_broker_provider="aad",
                )
                self._session.add(new_user)
                await self._session.flush()

                refreshed = await self._session.execute(by_id_query(new_user.id))
                r = refreshed.first()
                if r:
                    return await self._entry_async(r[0], r[1], with_persona=False)
                return None
        except Exception:
            return None


def _persona_users(
    rows: list, mapped: list[tuple[uuid.UUID, str]], tenant_name: str
) -> list[dict[str, Any]]:
    users = {user.id: (user, role_name) for user, role_name in rows}
    return [
        _persona_user_dict(*users[uid], tenant_name, code)
        for uid, code in mapped
        if uid in users
    ]
