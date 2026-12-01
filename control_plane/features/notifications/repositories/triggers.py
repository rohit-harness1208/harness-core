"""Trigger candidate and notification-history queries (PostgreSQL, async).

Copied from ``processors/notification_trigger_processors/repositories.py``. The
queries are the same SQL.

Changes: each class is given the caller's ``AsyncSession`` (the old ones opened
their own session per query). ``users``, ``tenants``, ``persona_mapping``,
``personas`` (auth / tenancy) and ``sessions`` (conversations) are read through
lightweight ``sqlalchemy.table()`` stand-ins for the columns these joins use,
since only a table's owner may import its model.
``count_trigger_events_for_cadence`` (it needs the cadence window helper in
services) lives on the store in ``services/triggers/stores.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from libs.data_models.notification.notification_table_models import NotificationStatus
from sqlalchemy import and_, func, or_, select
from sqlalchemy import column as sa_column
from sqlalchemy import table as sa_table
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.database.models.notifications import (
    Notification as NotificationModel,
)

# Stand-ins for other owners' tables: only the columns these queries touch.
_users = sa_table(
    "users",
    sa_column("id"),
    sa_column("tenant_id"),
    sa_column("auth_broker_sub"),
    sa_column("provider_user_id"),
    sa_column("email_id"),
    sa_column("first_name"),
    sa_column("last_name"),
    sa_column("status"),
)
_tenants = sa_table("tenants", sa_column("id"), sa_column("tenant_name"))
_persona_mapping = sa_table(
    "persona_mapping",
    sa_column("tenant_id"),
    sa_column("user_id"),
    sa_column("persona_id"),
)
_personas = sa_table("personas", sa_column("id"), sa_column("persona_code"))
_sessions = sa_table(
    "sessions",
    sa_column("session_id"),
    sa_column("provider_user_id"),
    sa_column("deleted_at_ms"),
    sa_column("created_at"),
)
User = _users.c
Tenant = _tenants.c
PersonaMapping = _persona_mapping.c
Persona = _personas.c
SessionModel = _sessions.c

TRIGGER_EVENT_IDS = frozenset(
    ["usage.inactive_2d", "reminder.monday_precall", "reminder.friday_postcall"]
)


@dataclass(frozen=True)
class TriggerCandidate:
    user_id: str
    provider_user_id: str
    email_id: str | None
    first_name: str | None
    last_name: str | None
    last_session_at: datetime | None
    session_count: int


PersonaCandidate = TriggerCandidate


class TriggerCandidateRepository:
    """Read-only candidate lookups for notification triggers."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    @staticmethod
    def _rows_to_candidates(rows) -> list[TriggerCandidate]:
        return [
            TriggerCandidate(
                user_id=row[0],
                provider_user_id=row[1],
                email_id=row[2],
                first_name=row[3],
                last_name=row[4],
                last_session_at=row[5],
                session_count=int(row[6] or 0),
            )
            for row in rows
            if row[0] and row[1]
        ]

    async def list_active_candidates(self, tenant_name: str) -> list[TriggerCandidate]:
        session_join = and_(
            SessionModel.provider_user_id == User.provider_user_id,
            SessionModel.deleted_at_ms.is_(None),
        )

        query = (
            select(
                User.auth_broker_sub,
                User.provider_user_id,
                User.email_id,
                User.first_name,
                User.last_name,
                func.max(SessionModel.created_at).label("last_session_at"),
                func.count(func.distinct(SessionModel.session_id)).label(
                    "session_count"
                ),
            )
            .join(_tenants, User.tenant_id == Tenant.id)
            .outerjoin(_sessions, session_join)
            .where(Tenant.tenant_name == tenant_name)
            .where(User.status == "active")
            .where(User.auth_broker_sub.is_not(None))
            .group_by(
                User.auth_broker_sub,
                User.provider_user_id,
                User.email_id,
                User.first_name,
                User.last_name,
            )
        )

        rows = (await self._session.execute(query)).all()

        return self._rows_to_candidates(rows)

    async def list_persona_candidates(
        self, tenant_name: str, persona: str = "tam"
    ) -> list[TriggerCandidate]:
        session_join = and_(
            SessionModel.provider_user_id == User.provider_user_id,
            SessionModel.deleted_at_ms.is_(None),
        )

        query = (
            select(
                User.auth_broker_sub,
                User.provider_user_id,
                User.email_id,
                User.first_name,
                User.last_name,
                func.max(SessionModel.created_at).label("last_session_at"),
                func.count(func.distinct(SessionModel.session_id)).label(
                    "session_count"
                ),
            )
            .join(_tenants, User.tenant_id == Tenant.id)
            .join(
                _persona_mapping,
                and_(
                    PersonaMapping.tenant_id == User.tenant_id,
                    PersonaMapping.user_id == User.id,
                ),
            )
            .join(_personas, Persona.id == PersonaMapping.persona_id)
            .outerjoin(_sessions, session_join)
            .where(Tenant.tenant_name == tenant_name)
            .where(func.lower(Persona.persona_code) == persona.lower())
            .where(User.status == "active")
            .where(User.auth_broker_sub.is_not(None))
            .group_by(
                User.auth_broker_sub,
                User.provider_user_id,
                User.email_id,
                User.first_name,
                User.last_name,
            )
        )

        rows = (await self._session.execute(query)).all()

        return self._rows_to_candidates(rows)

    # NOTE: Testing-only method — meant to be removed after dev validation.
    _DEV_TEST_PROVIDER_USER_IDS = frozenset(
        ["pathap11", "madhuka1", "vasantr2", "cvka", "patilc10", "hegded1"]
    )

    async def list_dev_test_candidates(
        self, tenant_name: str
    ) -> list[PersonaCandidate]:
        """Return a fixed set of users for dev testing, no persona/status filtering."""
        query = (
            select(
                User.auth_broker_sub,
                User.provider_user_id,
                User.email_id,
                User.first_name,
                User.last_name,
            )
            .join(_tenants, User.tenant_id == Tenant.id)
            .where(Tenant.tenant_name == tenant_name)
            .where(
                func.lower(User.provider_user_id).in_(self._DEV_TEST_PROVIDER_USER_IDS)
            )
            .where(User.auth_broker_sub.is_not(None))
        )

        rows = (await self._session.execute(query)).all()

        return [
            PersonaCandidate(
                user_id=row[0],
                provider_user_id=row[1],
                email_id=row[2],
                first_name=row[3],
                last_name=row[4],
                last_session_at=None,
                session_count=0,
            )
            for row in rows
            if row[0] and row[1]
        ]


class NotificationHistoryRepository:
    """Query previously emitted notifications for idempotency."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    @staticmethod
    def _active_status_filter():
        return or_(
            NotificationModel.status.is_(None),
            NotificationModel.status.in_(
                [
                    NotificationStatus.QUEUED.value,
                    NotificationStatus.SENT.value,
                ]
            ),
        )

    async def has_event_in_window(
        self,
        user_id: str,
        event_id: str,
        start: datetime,
        end: datetime,
    ) -> bool:
        start_sec = int(start.timestamp())
        end_sec = int(end.timestamp())
        query = (
            select(NotificationModel.notification_id)
            .where(NotificationModel.user_id == user_id)
            .where(NotificationModel.event_id == event_id)
            .where(NotificationModel.created_at_sec >= start_sec)
            .where(NotificationModel.created_at_sec < end_sec)
            .where(self._active_status_filter())
            .limit(1)
        )

        return (await self._session.execute(query)).first() is not None

    async def count_events_in_window(
        self,
        user_id: str,
        event_ids: frozenset[str] | set[str],
        start: datetime,
        end: datetime,
    ) -> int:
        start_sec = int(start.timestamp())
        end_sec = int(end.timestamp())
        query = (
            select(func.count())
            .select_from(NotificationModel)
            .where(NotificationModel.user_id == user_id)
            .where(NotificationModel.event_id.in_(event_ids))
            .where(NotificationModel.created_at_sec >= start_sec)
            .where(NotificationModel.created_at_sec < end_sec)
            .where(self._active_status_filter())
        )

        result = await self._session.execute(query)
        return result.scalar() or 0
