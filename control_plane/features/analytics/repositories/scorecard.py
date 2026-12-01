"""The scorecard's queries: per-user activity counts, active days (streaks,
weekly bonus, "this week"), one user's counts and persona, and the filter
options.

Copied from ``analytics/dashboard/scorecard_service.py`` (the methods that
built and ran SQLAlchemy queries; the scoring stays in
``services/scorecard.py``). Same queries. Changes: methods of
``ScorecardRepository``, given the caller's ``AsyncSession`` (each old method
opened its own ``AsyncSessionLocal()``; the service opens one
``async_transaction()`` per call); the environment checks the old methods made
inline (``_restrict_to_rep_role``, ``_text_run_enabled``) are passed in by the
service; ``_get_streaks`` is split (this file returns the active days, the
service computes the streaks); ``aliased(SessionModel)`` is
``SessionModel.alias()``. The other features' tables are read through
``repositories/_tables.py`` stand-ins.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from sqlalchemy import and_, case, cast, column, func, or_, select, table
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.types import Date

from control_plane.features.analytics.repositories._tables import (
    Persona,
    PersonaMapping,
    Role,
    Run,
    SessionModel,
    Tenant,
    User,
)

# crm_call_records has no ORM model (v2 writes it with raw SQL). Outbound rows
# are the Save/Submit log; at most one per (tenant, provider, session).
_CRM_CALL_RECORDS = table(
    "crm_call_records",
    column("session_id"),
    column("tenant"),
    column("direction"),
    column("status"),
    column("created_at"),
)

# v2 lifecycle values that mean "a draft exists but it is not submitted".
# FAILED and anything else do not count. Keep this in sync with
# ScorecardService.map_v2_crm_status.
_V2_CRM_DRAFTED_STATUSES = ("SAVED", "DRAFT", "PROCESSING", "PLANNED")

# A closed loop is a post-call debrief that reached CRM (drafted or submitted).
# It is "prepped" when the rep had a text/voice session in the window before the
# debrief started, and "on time" when the first v2 CRM write landed within the
# window after it. v1-only logs carry no write timestamp, so they are never on
# time.
CLOSED_LOOP_PREP_WINDOW = timedelta(hours=24)
CLOSED_LOOP_ON_TIME_WINDOW = timedelta(hours=2)
_PREP_SESSION_TYPES = ("text", "voice")


class ScorecardRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    @staticmethod
    def _v2_crm_status_subquery(tenant_name: str | None):
        """One v2 status per session: SUBMITTED wins over a draft-like status.

        ``logged_at`` is the earliest ``created_at`` among rows that count as
        logged. The outbound row is upserted per session, so ``created_at`` is
        the first write attempt; ``updated_at`` would move on later resubmits.
        """
        crm = _CRM_CALL_RECORDS
        status = func.upper(crm.c.status)
        is_submitted = status == "SUBMITTED"
        is_drafted = status.in_(_V2_CRM_DRAFTED_STATUSES)
        collapsed = case(
            (func.bool_or(is_submitted), "SUBMITTED"),
            (func.bool_or(is_drafted), "SAVED"),
            else_=None,
        )
        logged_at = func.min(crm.c.created_at).filter(or_(is_submitted, is_drafted))
        query = (
            select(
                crm.c.session_id.label("session_id"),
                collapsed.label("v2_status"),
                logged_at.label("logged_at"),
            )
            .where(crm.c.direction == "outbound")
            .where(crm.c.session_id.isnot(None))
            .group_by(crm.c.session_id)
        )
        if tenant_name:
            query = query.where(crm.c.tenant == tenant_name)
        return query.subquery()

    @staticmethod
    def _effective_crm_status_expr(v2_status_col):
        """v1 post_call_crm_logging_status, else the collapsed v2 status."""
        mapped = case(
            (v2_status_col == "SUBMITTED", "submitted"),
            (v2_status_col == "SAVED", "drafted"),
            else_=None,
        )
        return func.coalesce(SessionModel.post_call_crm_logging_status, mapped)

    @staticmethod
    def _closed_loop_exprs(v2_crm, effective_crm):
        """(closed_loop, on_time, prepped) boolean filters for a sessions row."""
        closed_loop = and_(
            SessionModel.session_type == "post_call",
            effective_crm.in_(("drafted", "submitted")),
        )
        on_time = and_(
            closed_loop,
            v2_crm.c.logged_at.isnot(None),
            v2_crm.c.logged_at <= SessionModel.created_at + CLOSED_LOOP_ON_TIME_WINDOW,
        )
        prep = SessionModel.alias()  # was aliased(SessionModel)
        had_prep = (
            select(prep.session_id)
            .where(prep.user_id == SessionModel.user_id)
            .where(prep.session_type.in_(_PREP_SESSION_TYPES))
            .where(prep.deleted_at_ms.is_(None))
            .where(or_(prep.source.is_(None), prep.source != "polaris_hq"))
            .where(prep.created_at >= SessionModel.created_at - CLOSED_LOOP_PREP_WINDOW)
            .where(prep.created_at < SessionModel.created_at)
            .correlate(SessionModel)
            .exists()
        )
        return closed_loop, on_time, and_(closed_loop, had_prep)

    async def get_filter_options(self, tenant_name: str) -> dict:
        """Return the persona and therapeutic-area options for a tenant's filters.

        Both are single-select dropdown sources:
        - `personas`: every persona defined for the tenant (from the `personas`
          lookup table), as {code, name}.
        - `therapeuticAreas`: the distinct, non-null `persona_mapping.ta` values
          that actually have mapped users in the tenant.
        """
        persona_q = (
            select(Persona.persona_code, Persona.name)
            .join(Tenant, Persona.tenant_id == Tenant.id)
            .where(Tenant.tenant_name == tenant_name)
            .order_by(Persona.persona_code)
        )
        ta_q = (
            select(PersonaMapping.ta)
            .join(Tenant, PersonaMapping.tenant_id == Tenant.id)
            .where(Tenant.tenant_name == tenant_name)
            .where(PersonaMapping.ta.isnot(None))
            .distinct()
            .order_by(PersonaMapping.ta)
        )

        db = self._session
        persona_rows = (await db.execute(persona_q)).all()
        ta_rows = (await db.execute(ta_q)).all()

        return {
            "personas": [
                {"code": r.persona_code, "name": r.name} for r in persona_rows
            ],
            "therapeuticAreas": [r.ta for r in ta_rows if r.ta],
        }

    async def _get_per_user_counts(
        self,
        tenant_name: str,
        start_dt: datetime,
        end_dt: datetime,
        persona: str | None = None,
        ta: str | None = None,
        *,
        restrict_to_rep_role: bool,
        text_run_enabled: bool,
    ) -> list[dict]:
        """Aggregate per-user activity counts for all users in the tenant.

        Starts from the users table (LEFT JOIN sessions) so zero-activity users
        are included. text_run is aggregated separately from runs and merged.

        `persona` / `ta` optionally narrow the cohort by persona code and
        therapeutic area; applying either excludes users without a matching
        persona mapping.
        """
        not_polaris = or_(
            SessionModel.source.is_(None),
            SessionModel.source != "polaris_hq",
        )
        session_join = and_(
            SessionModel.user_id == User.auth_broker_sub,
            SessionModel.deleted_at_ms.is_(None),
            not_polaris,
            SessionModel.created_at >= start_dt,
            SessionModel.created_at < end_dt,
        )
        v2_crm = ScorecardRepository._v2_crm_status_subquery(tenant_name)
        effective_crm = ScorecardRepository._effective_crm_status_expr(
            v2_crm.c.v2_status
        )
        closed_loop, on_time, prepped = ScorecardRepository._closed_loop_exprs(
            v2_crm, effective_crm
        )

        session_q = (
            select(
                User.auth_broker_sub.label("user_id"),
                User.provider_user_id.label("provider_user_id"),
                User.first_name.label("first_name"),
                User.last_name.label("last_name"),
                User.email_id.label("email_id"),
                Persona.persona_code.label("persona"),
                PersonaMapping.ta.label("ta"),
                func.count(SessionModel.session_id)
                .filter(SessionModel.session_type == "text")
                .label("text_session"),
                func.count(SessionModel.session_id)
                .filter(SessionModel.session_type == "voice")
                .label("voice_session"),
                func.count(SessionModel.session_id)
                .filter(SessionModel.session_type == "post_call")
                .label("post_call"),
                func.count(SessionModel.session_id)
                .filter(effective_crm == "drafted")
                .label("crm_drafted"),
                func.count(SessionModel.session_id)
                .filter(effective_crm == "submitted")
                .label("crm_submitted"),
                func.count(SessionModel.session_id)
                .filter(closed_loop)
                .label("closed_loop"),
                func.count(SessionModel.session_id)
                .filter(on_time)
                .label("closed_loop_on_time"),
                func.count(SessionModel.session_id)
                .filter(prepped)
                .label("closed_loop_prepped"),
            )
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(Role, User.role_id == Role.id)
            .outerjoin(SessionModel, session_join)
            .outerjoin(v2_crm, v2_crm.c.session_id == SessionModel.session_id)
            .outerjoin(PersonaMapping, PersonaMapping.user_id == User.id)
            .outerjoin(Persona, Persona.id == PersonaMapping.persona_id)
            .where(Tenant.tenant_name == tenant_name)
            .group_by(
                User.auth_broker_sub,
                User.provider_user_id,
                User.first_name,
                User.last_name,
                User.email_id,
                Persona.persona_code,
                PersonaMapping.ta,
            )
        )
        if restrict_to_rep_role:
            session_q = session_q.where(Role.role_name == "user")
        if persona:
            session_q = session_q.where(Persona.persona_code == persona)
        if ta:
            session_q = session_q.where(PersonaMapping.ta == ta)

        # text_run from runs, grouped by user_id (= Cognito sub = auth_broker_sub).
        # Only issued when the metric is enabled — see _text_run_enabled: the
        # data->>'run_type' filter otherwise triggers a full de-TOASTing seq scan
        # of the runs table for a result that would be scored as 0.
        text_run_enabled = text_run_enabled

        db = self._session
        session_rows = (await db.execute(session_q)).all()
        run_rows = []
        if text_run_enabled:
            run_q = (
                select(
                    Run.user_id.label("user_id"),
                    func.count().label("text_run"),
                )
                .where(Run.data["run_type"].astext == "text")
                .where(Run.created_at >= start_dt)
                .where(Run.created_at < end_dt)
                .group_by(Run.user_id)
            )
            run_rows = (await db.execute(run_q)).all()

        text_run_by_user = {r.user_id: (r.text_run or 0) for r in run_rows}

        results = []
        for r in session_rows:
            results.append(
                {
                    "user_id": r.user_id,
                    "provider_user_id": r.provider_user_id,
                    "first_name": r.first_name,
                    "last_name": r.last_name,
                    "email_id": r.email_id,
                    "persona": r.persona,
                    "ta": r.ta,
                    "text_session": r.text_session or 0,
                    "voice_session": r.voice_session or 0,
                    "post_call": r.post_call or 0,
                    "crm_drafted": r.crm_drafted or 0,
                    "crm_submitted": r.crm_submitted or 0,
                    "closed_loop": r.closed_loop or 0,
                    "closed_loop_on_time": r.closed_loop_on_time or 0,
                    "closed_loop_prepped": r.closed_loop_prepped or 0,
                    "text_run": text_run_by_user.get(r.user_id, 0),
                }
            )
        return results

    async def _get_streak_active_days(
        self,
        tenant_name: str,
        *,
        restrict_to_rep_role: bool,
    ) -> dict[str, set[date]]:
        """Every user's active weekdays over their full history (the query half of
        the old ``_get_streaks``; the service computes the streaks).

        Returns {auth_broker_sub -> set of active dates}.
        """
        not_polaris = or_(
            SessionModel.source.is_(None),
            SessionModel.source != "polaris_hq",
        )

        q = (
            select(
                User.auth_broker_sub.label("user_id"),
                cast(SessionModel.created_at, Date).label("active_date"),
            )
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(Role, User.role_id == Role.id)
            .join(
                SessionModel,
                and_(
                    SessionModel.user_id == User.auth_broker_sub,
                    SessionModel.deleted_at_ms.is_(None),
                    not_polaris,
                ),
            )
            .where(Tenant.tenant_name == tenant_name)
            .group_by(User.auth_broker_sub, cast(SessionModel.created_at, Date))
        )
        if restrict_to_rep_role:
            q = q.where(Role.role_name == "user")

        db = self._session
        rows = (await db.execute(q)).all()

        active_days: dict[str, set[date]] = {}
        for r in rows:
            if r.user_id is None or r.active_date is None:
                continue
            active_days.setdefault(r.user_id, set()).add(r.active_date)

        return active_days

    async def _get_active_days_in_range(
        self,
        tenant_name: str,
        start_dt: datetime,
        end_dt: datetime,
        *,
        restrict_to_rep_role: bool,
    ) -> dict[str, set[date]]:
        """Return {auth_broker_sub -> set of active dates} within [start_dt, end_dt).

        Unlike `_get_streaks` (which scans full history), this is bounded to the
        given window so it can drive the per-full-week bonus over a leaderboard
        date range.
        """
        not_polaris = or_(
            SessionModel.source.is_(None),
            SessionModel.source != "polaris_hq",
        )

        q = (
            select(
                User.auth_broker_sub.label("user_id"),
                cast(SessionModel.created_at, Date).label("active_date"),
            )
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(Role, User.role_id == Role.id)
            .join(
                SessionModel,
                and_(
                    SessionModel.user_id == User.auth_broker_sub,
                    SessionModel.deleted_at_ms.is_(None),
                    not_polaris,
                    SessionModel.created_at >= start_dt,
                    SessionModel.created_at < end_dt,
                ),
            )
            .where(Tenant.tenant_name == tenant_name)
            .group_by(User.auth_broker_sub, cast(SessionModel.created_at, Date))
        )
        if restrict_to_rep_role:
            q = q.where(Role.role_name == "user")

        db = self._session
        rows = (await db.execute(q)).all()

        active_days: dict[str, set[date]] = {}
        for r in rows:
            if r.user_id is None or r.active_date is None:
                continue
            active_days.setdefault(r.user_id, set()).add(r.active_date)
        return active_days

    async def _get_user_active_days_in_range(
        self,
        user_id: str,
        start_dt: datetime,
        end_dt: datetime,
    ) -> set[date]:
        """Return the set of active dates for one user (by author sub) in a window."""
        not_polaris = or_(
            SessionModel.source.is_(None),
            SessionModel.source != "polaris_hq",
        )

        q = (
            select(cast(SessionModel.created_at, Date).label("active_date"))
            .where(SessionModel.user_id == user_id)
            .where(SessionModel.deleted_at_ms.is_(None))
            .where(not_polaris)
            .where(SessionModel.created_at >= start_dt)
            .where(SessionModel.created_at < end_dt)
            .group_by(cast(SessionModel.created_at, Date))
        )

        db = self._session
        rows = (await db.execute(q)).all()

        return {r.active_date for r in rows if r.active_date is not None}

    async def _get_user_persona(self, user_auth_broker_sub: str) -> str | None:
        """Return the user's tenant persona_code, or None if unmapped.

        Resolves the single persona via persona_mapping -> personas, keyed by the
        user's author sub (`users.auth_broker_sub`). At most one mapping exists
        per user (uq_persona_mapping_tenant_user), so this returns one value.
        """
        q = (
            select(Persona.persona_code)
            .select_from(User)
            .join(PersonaMapping, PersonaMapping.user_id == User.id)
            .join(Persona, Persona.id == PersonaMapping.persona_id)
            .where(User.auth_broker_sub == user_auth_broker_sub)
        )

        db = self._session
        return (await db.execute(q)).scalars().first()

    async def _get_single_user_counts(
        self,
        user_id: str,
        start_dt: datetime,
        end_dt: datetime,
        tenant_name: str | None = None,
        *,
        text_run_enabled: bool,
    ) -> dict:
        """Aggregate activity counts for one user (by author sub) in a window.

        ``tenant_name`` scopes the v2 CRM lookup. Callers that don't have it
        still match outbound rows by session id.
        """
        not_polaris = or_(
            SessionModel.source.is_(None),
            SessionModel.source != "polaris_hq",
        )
        v2_crm = ScorecardRepository._v2_crm_status_subquery(tenant_name)
        effective_crm = ScorecardRepository._effective_crm_status_expr(
            v2_crm.c.v2_status
        )
        closed_loop, on_time, prepped = ScorecardRepository._closed_loop_exprs(
            v2_crm, effective_crm
        )

        session_q = (
            select(
                func.count(SessionModel.session_id)
                .filter(SessionModel.session_type == "text")
                .label("text_session"),
                func.count(SessionModel.session_id)
                .filter(SessionModel.session_type == "voice")
                .label("voice_session"),
                func.count(SessionModel.session_id)
                .filter(SessionModel.session_type == "post_call")
                .label("post_call"),
                func.count(SessionModel.session_id)
                .filter(effective_crm == "drafted")
                .label("crm_drafted"),
                func.count(SessionModel.session_id)
                .filter(effective_crm == "submitted")
                .label("crm_submitted"),
                func.count(SessionModel.session_id)
                .filter(closed_loop)
                .label("closed_loop"),
                func.count(SessionModel.session_id)
                .filter(on_time)
                .label("closed_loop_on_time"),
                func.count(SessionModel.session_id)
                .filter(prepped)
                .label("closed_loop_prepped"),
            )
            .select_from(SessionModel)
            .outerjoin(v2_crm, v2_crm.c.session_id == SessionModel.session_id)
            .where(SessionModel.user_id == user_id)
            .where(SessionModel.deleted_at_ms.is_(None))
            .where(not_polaris)
            .where(SessionModel.created_at >= start_dt)
            .where(SessionModel.created_at < end_dt)
        )

        db = self._session
        session_row = (await db.execute(session_q)).one()
        # Skip the runs query while text_run is disabled (see
        # _text_run_enabled); its count would be scored as 0.
        text_run = 0
        if text_run_enabled:
            run_q = (
                select(func.count().label("text_run"))
                .where(Run.user_id == user_id)
                .where(Run.data["run_type"].astext == "text")
                .where(Run.created_at >= start_dt)
                .where(Run.created_at < end_dt)
            )
            text_run = (await db.execute(run_q)).scalar() or 0

        return {
            "text_session": session_row.text_session or 0,
            "voice_session": session_row.voice_session or 0,
            "post_call": session_row.post_call or 0,
            "crm_drafted": session_row.crm_drafted or 0,
            "crm_submitted": session_row.crm_submitted or 0,
            "closed_loop": session_row.closed_loop or 0,
            "closed_loop_on_time": session_row.closed_loop_on_time or 0,
            "closed_loop_prepped": session_row.closed_loop_prepped or 0,
            "text_run": text_run,
        }
