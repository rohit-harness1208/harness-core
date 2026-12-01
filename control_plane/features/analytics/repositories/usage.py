"""Usage queries for the analytics metrics and the HQ dashboards: active
users, pre-/post-call usage, never-logged-in users, CRM-drafted sessions,
daily active users and the aggregated per-user metrics.

Copied from ``libs/database/user_repository.py`` (the usage part,
``get_active_users_async`` … ``get_daily_active_users_async``). Each method
gives the same answer as the old function of the same name, with the same SQL.

Changes: functions became methods of ``UsageRepository``, which is given the
caller's ``AsyncSession`` (each old function opened its own
``AsyncSessionLocal()``; the caller opens one ``async_transaction()`` per
call). Not copied: ``get_users_by_persona_async`` (auth's copy is used) and
the login/ACL half of the old module (auth's). ``get_users_by_weekly_usage_async``
is copied and marked UNUSED.

The tables belong to auth (users, roles), tenancy (tenants, personas,
persona_mapping) and conversations (sessions, runs); only their owners'
repositories may import the models. They are read through ``table()``
stand-ins (``repositories/_tables.py``) with the models' column types, so the
old query code reads unchanged (``User.provider_user_id``, ``.join(Tenant, ...)``).
"""

from __future__ import annotations

import logging
from datetime import datetime

from sqlalchemy import and_, case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


from control_plane.features.analytics.repositories._tables import (  # noqa: E402
    Persona,
    PersonaMapping,
    Run,
    SessionModel,
    Tenant,
    User,
)


def _apply_datetime_window(
    q,
    column,
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
):
    if start_dt is not None:
        q = q.where(column >= start_dt)
    if end_dt is not None:
        q = q.where(column < end_dt)
    return q


def _persona_mapping_join_condition():
    return and_(
        PersonaMapping.tenant_id == User.tenant_id,
        PersonaMapping.user_id == User.id,
    )


def _filter_by_persona(q, persona: str):
    return (
        q.join(
            PersonaMapping,
            _persona_mapping_join_condition(),
        )
        .join(Persona, Persona.id == PersonaMapping.persona_id)
        .where(func.lower(Persona.persona_code) == persona.lower())
    )


class UsageRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_active_users_async(
        self,
        tenant_name: str,
        cognito_subs: set[str],
        persona: str = "tam",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
        include_session_count: bool = False,
    ) -> list:
        """Async: return active users with the given persona who have non-deleted sessions.

        Args:
            tenant_name: Tenant name to scope the query.
            cognito_subs: Set of Cognito user subs to filter sessions by.
                Only sessions with user_id matching a known Cognito sub are counted.
            persona: User persona filter (default 'tam').
            start_dt: Inclusive lower bound for session creation time.
            end_dt: Exclusive upper bound for session creation time.
            include_session_count: If True, return session_count per user ordered desc.
                If False, return distinct users.
        """

        columns = [User.provider_user_id, User.email_id, Tenant.tenant_name]
        if include_session_count:
            columns.append(
                func.count(func.distinct(SessionModel.session_id)).label(
                    "session_count"
                )
            )

        q = (
            select(*columns)
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(SessionModel, SessionModel.user_id == User.auth_broker_sub)
        )

        if include_session_count:
            q = q.join(Run, Run.session_id == SessionModel.session_id)

        q = q.where(Tenant.tenant_name == tenant_name)
        q = _filter_by_persona(q, persona)
        q = q.where(SessionModel.deleted_at_ms == None)
        q = q.where(SessionModel.user_id.in_(cognito_subs))

        q = _apply_datetime_window(q, SessionModel.created_at, start_dt, end_dt)

        if include_session_count:
            q = q.group_by(User.provider_user_id, User.email_id, Tenant.tenant_name)
            q = q.order_by(func.count(func.distinct(SessionModel.session_id)).desc())
        else:
            q = q.distinct()

        session = self._session
        result = await session.execute(q)
        rows = result.all()

        # [DEBUG] Run unfiltered count to compare
        q_debug = (
            select(func.count(func.distinct(User.id)))
            .select_from(SessionModel)
            .join(User, SessionModel.user_id == User.auth_broker_sub)
            .join(Tenant, User.tenant_id == Tenant.id)
            .where(Tenant.tenant_name == tenant_name)
            .where(SessionModel.deleted_at_ms == None)
        )
        q_debug = _filter_by_persona(q_debug, persona)
        q_debug = _apply_datetime_window(
            q_debug,
            SessionModel.created_at,
            start_dt,
            end_dt,
        )
        debug_result = await session.execute(q_debug)
        unfiltered_count = debug_result.scalar()
        logger.info(
            f"[DEBUG] get_active_users_async: cognito_subs={len(cognito_subs)}, "
            f"start_dt={start_dt}, end_dt={end_dt}, "
            f"unfiltered_user_count={unfiltered_count}, filtered_rows={len(rows)}"
        )

        return rows

    async def get_post_call_usage_async(
        self,
        tenant_name: str,
        cognito_subs: set[str],
        persona: str = "tam",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
    ) -> list:
        """Async: return TAMs with post-call sessions in the selected date range.

        Returns post_call_count and active_post_call_days per user, sorted by
        post_call_count descending. Only users with at least one post-call session
        are included.
        """

        post_call_stats = (
            select(
                SessionModel.user_id.label("auth_broker_sub"),
                func.count(func.distinct(SessionModel.session_id)).label(
                    "post_call_count"
                ),
                func.count(func.distinct(func.date(SessionModel.created_at))).label(
                    "active_post_call_days"
                ),
            )
            .where(SessionModel.user_id.in_(cognito_subs))
            .where(SessionModel.session_type == "post_call")
            .where(SessionModel.deleted_at_ms == None)
        )
        post_call_stats = _apply_datetime_window(
            post_call_stats,
            SessionModel.created_at,
            start_dt,
            end_dt,
        )
        post_call_stats = post_call_stats.group_by(SessionModel.user_id).subquery()

        q = (
            select(
                User.provider_user_id,
                User.email_id,
                Tenant.tenant_name,
                post_call_stats.c.post_call_count,
                post_call_stats.c.active_post_call_days,
            )
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(
                post_call_stats,
                post_call_stats.c.auth_broker_sub == User.auth_broker_sub,
            )
            .where(Tenant.tenant_name == tenant_name)
            .order_by(post_call_stats.c.post_call_count.desc())
        )
        q = _filter_by_persona(q, persona)

        session = self._session
        result = await session.execute(q)
        return result.all()

    # UNUSED: no callers on dev as of 2026-11-04 (only tests); copied by the
    # copy rule, review after the refactor.
    async def get_users_by_weekly_usage_async(
        self,
        tenant_name: str,
        cognito_subs: set[str],
        persona: str = "tam",
    ) -> list:
        """Async: return all users with their distinct active session days in the last 7 days.

        Uses a LEFT JOIN so users with zero sessions get active_days = 0.
        """
        from datetime import datetime, timedelta, timezone

        cutoff = datetime.now(timezone.utc) - timedelta(days=7)

        session_days = (
            select(
                SessionModel.user_id.label("auth_broker_sub"),
                func.count(func.distinct(func.date(SessionModel.created_at))).label(
                    "active_days"
                ),
                func.count(SessionModel.session_id).label("session_count"),
            )
            .where(SessionModel.created_at >= cutoff)
            .where(SessionModel.user_id.in_(cognito_subs))
            .group_by(SessionModel.user_id)
            .subquery()
        )

        q = (
            select(
                User.provider_user_id,
                User.email_id,
                Tenant.tenant_name,
                func.coalesce(session_days.c.active_days, 0).label("active_days"),
                func.coalesce(session_days.c.session_count, 0).label("session_count"),
            )
            .join(Tenant, User.tenant_id == Tenant.id)
            .outerjoin(
                session_days, session_days.c.auth_broker_sub == User.auth_broker_sub
            )
            .where(Tenant.tenant_name == tenant_name)
        )
        q = _filter_by_persona(q, persona)

        session = self._session
        result = await session.execute(q)
        return result.all()

    async def get_pre_call_usage_async(
        self,
        tenant_name: str,
        cognito_subs: set[str],
        persona: str = "tam",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
    ) -> list:
        """Async: return TAMs with pre-call sessions (text/voice) in the selected date range.

        Returns pre_call_count and active_pre_call_days per user, sorted by
        pre_call_count descending. Only users with at least one pre-call session
        are included.
        """

        pre_call_stats = (
            select(
                SessionModel.user_id.label("auth_broker_sub"),
                func.count(func.distinct(SessionModel.session_id)).label(
                    "pre_call_count"
                ),
                func.count(func.distinct(func.date(SessionModel.created_at))).label(
                    "active_pre_call_days"
                ),
            )
            .where(SessionModel.user_id.in_(cognito_subs))
            .where(SessionModel.session_type.in_(["text", "voice"]))
            .where(SessionModel.deleted_at_ms == None)
        )
        pre_call_stats = _apply_datetime_window(
            pre_call_stats,
            SessionModel.created_at,
            start_dt,
            end_dt,
        )
        pre_call_stats = pre_call_stats.group_by(SessionModel.user_id).subquery()

        q = (
            select(
                User.provider_user_id,
                User.email_id,
                Tenant.tenant_name,
                pre_call_stats.c.pre_call_count,
                pre_call_stats.c.active_pre_call_days,
            )
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(
                pre_call_stats,
                pre_call_stats.c.auth_broker_sub == User.auth_broker_sub,
            )
            .where(Tenant.tenant_name == tenant_name)
            .order_by(pre_call_stats.c.pre_call_count.desc())
        )
        q = _filter_by_persona(q, persona)

        session = self._session
        result = await session.execute(q)
        return result.all()

    async def get_never_logged_in_users_async(
        self,
        tenant_name: str,
        persona: str = "tam",
        cognito_subs: set[str] | None = None,
    ) -> list:
        """Async: return users with the given persona who have zero matching sessions.

        When cognito_subs is provided, matches the rest of the analytics dashboard
        by only considering auth-backed sessions whose user_id is in that cohort.
        Otherwise, falls back to provider_user_id matching for legacy callers.
        """

        session_join_condition = SessionModel.provider_user_id == User.provider_user_id
        if cognito_subs is not None:
            session_join_condition = and_(
                SessionModel.user_id == User.auth_broker_sub,
                SessionModel.user_id.in_(cognito_subs),
            )

        q = (
            select(User.provider_user_id, User.email_id, Tenant.tenant_name)
            .join(Tenant, User.tenant_id == Tenant.id)
            .outerjoin(SessionModel, session_join_condition)
            .where(Tenant.tenant_name == tenant_name)
            .where(SessionModel.session_id == None)
        )
        q = _filter_by_persona(q, persona)

        session = self._session
        result = await session.execute(q)
        return result.all()

    async def get_crm_drafted_sessions_async(
        self,
        tenant_name: str,
        cognito_subs: set[str],
        persona: str = "tam",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
    ) -> list:
        """Async: return post-call sessions with CRM logging status drafted/submitted.

        Returns rows with: session_id, provider_user_id, tenant_name,
        post_call_crm_logging_status for the selected date range. Only sessions
        whose Cognito user_id matches a known tenant TAM are included.
        """

        q = (
            select(
                SessionModel.session_id,
                User.provider_user_id,
                Tenant.tenant_name,
                SessionModel.post_call_crm_logging_status,
            )
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(
                SessionModel,
                SessionModel.user_id == User.auth_broker_sub,
            )
            .where(Tenant.tenant_name == tenant_name)
            .where(SessionModel.user_id.in_(cognito_subs))
            .where(SessionModel.session_type == "post_call")
            .where(
                SessionModel.post_call_crm_logging_status.in_(["drafted", "submitted"])
            )
            .where(SessionModel.deleted_at_ms == None)
        )
        q = _filter_by_persona(q, persona)
        q = _apply_datetime_window(q, SessionModel.created_at, start_dt, end_dt)

        session = self._session
        result = await session.execute(q)
        return result.all()

    async def get_avg_daily_active_users_async(
        self,
        tenant_name: str,
        cognito_subs: set[str],
        persona: str = "tam",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
    ) -> list:
        """Async: return per-day distinct user counts for the selected date range.

        Returns rows of (session_date, user_count) for days that had activity.
        The service layer computes the average across the full selected range.
        """

        q = (
            select(
                func.date(SessionModel.created_at).label("session_date"),
                func.count(func.distinct(User.id)).label("user_count"),
            )
            .join(User, SessionModel.user_id == User.auth_broker_sub)
            .join(Tenant, User.tenant_id == Tenant.id)
            .where(Tenant.tenant_name == tenant_name)
            .where(SessionModel.deleted_at_ms == None)
            .where(SessionModel.user_id.in_(cognito_subs))
            .group_by(func.date(SessionModel.created_at))
        )
        q = _filter_by_persona(q, persona)
        q = _apply_datetime_window(q, SessionModel.created_at, start_dt, end_dt)

        session = self._session
        result = await session.execute(q)
        return result.all()

    async def get_users_with_runs_async(
        self,
        tenant_name: str,
        cognito_subs: set[str],
        persona: str = "tam",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
    ) -> list:
        """Async: return distinct TAM user_ids who have runs in the selected date range.

        Joins runs → users → tenants to scope by tenant and persona. Only sessions
        whose Cognito user_id matches a known tenant TAM are included.
        """

        q = (
            select(User.provider_user_id)
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(SessionModel, SessionModel.user_id == User.auth_broker_sub)
            .join(Run, Run.session_id == SessionModel.session_id)
            .where(Tenant.tenant_name == tenant_name)
            .where(SessionModel.user_id.in_(cognito_subs))
            .distinct()
        )
        q = _filter_by_persona(q, persona)
        q = _apply_datetime_window(q, Run.created_at, start_dt, end_dt)

        session = self._session
        result = await session.execute(q)
        return result.all()

    async def get_user_metrics_aggregated_async(
        self,
        tenant_name: str,
        cognito_subs: set[str],
        persona: str = "tam",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
    ) -> list:
        """Single aggregation query returning one row per user with all metrics.

        Columns returned per row:
            provider_user_id, email_id, tenant_name,
            total_session_count     – distinct non-deleted sessions all-time
            range_session_count     – non-deleted sessions in [start_dt, end_dt)
            pre_call_count          – distinct non-deleted text/voice sessions in range
            active_pre_call_days    – distinct days with pre-call sessions
            post_call_count         – distinct non-deleted post_call sessions in range
            active_post_call_days   – distinct days with post-call sessions
            crm_vai_count           – distinct non-deleted drafted/submitted post_call
            has_runs_in_range       – 1 if user has any run in range, else 0
        """

        date_in_range = (
            and_(
                SessionModel.created_at >= start_dt,
                SessionModel.created_at < end_dt,
            )
            if start_dt is not None and end_dt is not None
            else None
        )

        run_in_range = (
            and_(
                Run.created_at >= start_dt,
                Run.created_at < end_dt,
            )
            if start_dt is not None and end_dt is not None
            else None
        )

        columns = [
            User.provider_user_id,
            User.email_id,
            Tenant.tenant_name,
            func.count(
                func.distinct(
                    case(
                        (
                            SessionModel.deleted_at_ms == None,
                            SessionModel.session_id,
                        ),
                    )
                )
            ).label("total_session_count"),
        ]

        if date_in_range is not None:
            columns.extend(
                [
                    func.count(
                        func.distinct(
                            case(
                                (
                                    and_(
                                        date_in_range,
                                        SessionModel.deleted_at_ms == None,
                                    ),
                                    SessionModel.session_id,
                                ),
                            )
                        )
                    ).label("range_session_count"),
                    # Distinct non-deleted sessions — the outerjoin to runs must
                    # not inflate usage counts when a session has multiple runs.
                    func.count(
                        func.distinct(
                            case(
                                (
                                    and_(
                                        date_in_range,
                                        SessionModel.deleted_at_ms == None,
                                        SessionModel.session_type.in_(
                                            ["text", "voice"]
                                        ),
                                    ),
                                    SessionModel.session_id,
                                ),
                            )
                        )
                    ).label("pre_call_count"),
                    func.count(
                        func.distinct(
                            case(
                                (
                                    and_(
                                        date_in_range,
                                        SessionModel.deleted_at_ms == None,
                                        SessionModel.session_type.in_(
                                            ["text", "voice"]
                                        ),
                                    ),
                                    func.date(SessionModel.created_at),
                                ),
                            )
                        )
                    ).label("active_pre_call_days"),
                    func.count(
                        func.distinct(
                            case(
                                (
                                    and_(
                                        date_in_range,
                                        SessionModel.deleted_at_ms == None,
                                        SessionModel.session_type == "post_call",
                                    ),
                                    SessionModel.session_id,
                                ),
                            )
                        )
                    ).label("post_call_count"),
                    func.count(
                        func.distinct(
                            case(
                                (
                                    and_(
                                        date_in_range,
                                        SessionModel.deleted_at_ms == None,
                                        SessionModel.session_type == "post_call",
                                    ),
                                    func.date(SessionModel.created_at),
                                ),
                            )
                        )
                    ).label("active_post_call_days"),
                    func.count(
                        func.distinct(
                            case(
                                (
                                    and_(
                                        date_in_range,
                                        SessionModel.deleted_at_ms == None,
                                        SessionModel.session_type == "post_call",
                                        SessionModel.post_call_crm_logging_status.in_(
                                            ["drafted", "submitted"]
                                        ),
                                    ),
                                    SessionModel.session_id,
                                ),
                            )
                        )
                    ).label("crm_vai_count"),
                ]
            )
        else:
            columns.extend(
                [
                    func.count(
                        func.distinct(
                            case(
                                (
                                    SessionModel.deleted_at_ms == None,
                                    SessionModel.session_id,
                                ),
                            )
                        )
                    ).label("range_session_count"),
                    func.count(
                        func.distinct(
                            case(
                                (
                                    and_(
                                        SessionModel.deleted_at_ms == None,
                                        SessionModel.session_type.in_(
                                            ["text", "voice"]
                                        ),
                                    ),
                                    SessionModel.session_id,
                                ),
                            )
                        )
                    ).label("pre_call_count"),
                    func.count(
                        func.distinct(
                            case(
                                (
                                    and_(
                                        SessionModel.deleted_at_ms == None,
                                        SessionModel.session_type.in_(
                                            ["text", "voice"]
                                        ),
                                    ),
                                    func.date(SessionModel.created_at),
                                ),
                            )
                        )
                    ).label("active_pre_call_days"),
                    func.count(
                        func.distinct(
                            case(
                                (
                                    and_(
                                        SessionModel.deleted_at_ms == None,
                                        SessionModel.session_type == "post_call",
                                    ),
                                    SessionModel.session_id,
                                ),
                            )
                        )
                    ).label("post_call_count"),
                    func.count(
                        func.distinct(
                            case(
                                (
                                    and_(
                                        SessionModel.deleted_at_ms == None,
                                        SessionModel.session_type == "post_call",
                                    ),
                                    func.date(SessionModel.created_at),
                                ),
                            )
                        )
                    ).label("active_post_call_days"),
                    func.count(
                        func.distinct(
                            case(
                                (
                                    and_(
                                        SessionModel.deleted_at_ms == None,
                                        SessionModel.session_type == "post_call",
                                        SessionModel.post_call_crm_logging_status.in_(
                                            ["drafted", "submitted"]
                                        ),
                                    ),
                                    SessionModel.session_id,
                                ),
                            )
                        )
                    ).label("crm_vai_count"),
                ]
            )

        if run_in_range is not None:
            columns.append(
                func.max(case((run_in_range, 1), else_=0)).label("has_runs_in_range")
            )
        else:
            columns.append(
                func.max(case((Run.created_at != None, 1), else_=0)).label(
                    "has_runs_in_range"
                )
            )

        q = (
            select(*columns)
            .join(Tenant, User.tenant_id == Tenant.id)
            .outerjoin(
                SessionModel,
                and_(
                    SessionModel.user_id == User.auth_broker_sub,
                    SessionModel.user_id.in_(cognito_subs),
                ),
            )
            .outerjoin(Run, Run.session_id == SessionModel.session_id)
            .where(Tenant.tenant_name == tenant_name)
        )
        q = _filter_by_persona(q, persona)
        q = q.group_by(User.provider_user_id, User.email_id, Tenant.tenant_name)

        session = self._session
        result = await session.execute(q)
        return result.all()

    async def get_daily_active_users_async(
        self,
        tenant_name: str,
        cognito_subs: set[str],
        persona: str = "tam",
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
    ) -> list:
        """Per-day distinct user count for avg DAU calculation."""

        q = (
            select(
                func.date(SessionModel.created_at).label("session_date"),
                func.count(func.distinct(User.id)).label("user_count"),
            )
            .select_from(SessionModel)
            .join(User, SessionModel.user_id == User.auth_broker_sub)
            .join(Tenant, User.tenant_id == Tenant.id)
            .where(Tenant.tenant_name == tenant_name)
            .where(SessionModel.deleted_at_ms == None)
            .where(SessionModel.user_id.in_(cognito_subs))
        )
        q = _filter_by_persona(q, persona)
        q = _apply_datetime_window(q, SessionModel.created_at, start_dt, end_dt)
        q = q.group_by(func.date(SessionModel.created_at))

        session = self._session
        result = await session.execute(q)
        return result.all()
