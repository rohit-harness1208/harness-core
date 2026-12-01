"""
Activity scorecard leaderboard service.

Computes an HQ-facing leaderboard that ranks all users in a tenant by total
activity points over a date range. Activities are counted from the `sessions`
and `runs` tables and converted to points via ACTIVITY_POINTS_CONFIG. The
backend owns the scoring formula (points = count * points_per_unit for enabled
metrics); the frontend renders the ranked breakdown. Closed loops (post-call
debriefs that reached CRM), streak saves and weekly quests are derived from the
same tables; nothing is persisted.

Copied from ``analytics/dashboard/scorecard_service.py``. Changes: the methods
that built and ran SQLAlchemy queries run them through ``ScorecardRepository``
in one ``async_transaction()`` each (same SQL; services may not use
SQLAlchemy), passing it the environment checks they made inline; the
environment is Settings ``deployment.environment`` (``ENVIRONMENT``) read when
used. Scoring, streaks and the public wrappers are unchanged.
"""

import logging
from datetime import date, datetime, time, timedelta, timezone

from control_plane.config import get_settings
from control_plane.database.engine import async_transaction
from control_plane.features.analytics.repositories.scorecard import (
    _V2_CRM_DRAFTED_STATUSES,
    ScorecardRepository,
)
from control_plane.tenancy import client_user_directory

logger = logging.getLogger(__name__)

# The closed-loop windows and v2 statuses live with the queries
# (repositories/scorecard.py).

# One missed weekday per Mon-Fri week can be bridged without breaking a streak.
STREAK_SAVES_PER_WEEK = 1

# Weekly quests reset every Monday. Progress is the sum of the listed count
# keys over the current calendar week (same keys as ACTIVITY_POINTS_CONFIG).
WEEKLY_QUESTS = [
    {
        "key": "prep_calls",
        "label": "Prep 3 calls with Harness",
        "count_keys": ("text_session", "voice_session"),
        "target": 3,
    },
    {
        "key": "log_on_time",
        "label": "Log 2 calls within 2 hours",
        "count_keys": ("closed_loop_on_time",),
        "target": 2,
    },
    {
        "key": "post_call_debrief",
        "label": "Do a post-call debrief",
        "count_keys": ("post_call",),
        "target": 1,
    },
]

EMPTY_PERSONAL_METADATA = {
    "today": None,
    "pastWeek": None,
    "thisWeek": None,
    "currentStreak": 0,
    "maxStreak": 0,
    "streakSavesLeft": 0,
    "weeklyQuests": None,
    "metadata": None,
}

# Scoring config. `enabled` toggles whether a metric contributes to the total
# (disabled metrics are still returned with points=0 so the frontend can show
# them greyed out). `points_per_unit` is the weight applied per counted item.
ACTIVITY_POINTS_CONFIG = {
    "version": 3,
    "metrics": [
        {
            "key": "text_session",
            "label": "Text Session",
            "enabled": True,
            "points_per_unit": 1,
        },
        {
            "key": "voice_session",
            "label": "Voice Session",
            "enabled": True,
            "points_per_unit": 1,
        },
        {
            "key": "post_call",
            "label": "Post Call",
            "enabled": True,
            "points_per_unit": 1,
        },
        {
            "key": "crm_drafted",
            "label": "CRM Drafted",
            "enabled": True,
            "points_per_unit": 1,
        },
        {
            "key": "crm_submitted",
            "label": "CRM Submitted",
            "enabled": True,
            "points_per_unit": 2,
        },
        {
            "key": "closed_loop",
            "label": "Closed Loop",
            "enabled": True,
            "points_per_unit": 3,
        },
        {
            "key": "closed_loop_on_time",
            "label": "Logged Within 2h",
            "enabled": True,
            "points_per_unit": 2,
        },
        {
            "key": "text_run",
            "label": "Text Run",
            "enabled": False,
            "points_per_unit": 1,
        },
    ],
}


class ScorecardService:
    @staticmethod
    def _text_run_enabled() -> bool:
        """Whether the text_run metric currently contributes to scoring.

        Gates the (expensive) runs aggregation. run_type lives inside the runs
        table's large JSONB `data` column, so filtering on data->>'run_type'
        forces a full de-TOASTing sequential scan of the whole runs table on
        every leaderboard load. While text_run is disabled its count is scored
        as 0, so running the query is pure wasted work — skip it.
        """
        return any(
            metric["key"] == "text_run" and metric["enabled"]
            for metric in ACTIVITY_POINTS_CONFIG["metrics"]
        )

    @staticmethod
    def _restrict_to_rep_role() -> bool:
        """Whether the cohort should be limited to rep users (role == 'user').

        Only prod has real `role = 'user'` non-impersonated activity. Dev/QA have
        no such data, so there we include all roles to keep the feature testable.
        """
        env = (get_settings().deployment.environment or "").strip().lower()
        return env == "prod"

    @staticmethod
    async def get_leaderboard(
        tenant_name: str,
        start_date: date,
        end_date: date,
        limit: int | None = 5,
        persona: str | None = None,
        ta: str | None = None,
    ) -> dict:
        """Return the ranked activity leaderboard for all users in a tenant.

        Includes zero-activity users (ranked at the bottom). The date range is
        inclusive of both ends. Auth/tenant scoping is the caller's
        responsibility; this method scopes the cohort to `tenant_name`.

        `limit` caps how many ranked entries are returned (default 5). The
        reported `totalUsers` always reflects the full cohort, not the slice.

        `persona` and `ta` are optional single-select filters that narrow the
        cohort (e.g. so MSLs only compete with MSLs within the same therapeutic
        area). They combine with AND and exclude users without a matching
        persona mapping.
        """
        start_dt = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
        # Exclusive upper bound: include the entire end_date.
        end_dt = datetime.combine(end_date, time.min, tzinfo=timezone.utc) + timedelta(
            days=1
        )

        rows = await ScorecardService._get_per_user_counts(
            tenant_name, start_dt, end_dt, persona=persona, ta=ta
        )
        # Current weekday streaks are independent of the leaderboard date range.
        streak_map = await ScorecardService._get_streaks(tenant_name)
        # Active weekdays within the range power the per-full-week bonus.
        active_days_in_range = await ScorecardService._get_active_days_in_range(
            tenant_name, start_dt, end_dt
        )
        # "This week" progress (X/5) is the current calendar week (Mon-start),
        # independent of the leaderboard date range.
        today = datetime.now(timezone.utc).date()
        calendar_week_monday = today - timedelta(days=today.weekday())
        calendar_week_start = datetime.combine(
            calendar_week_monday, time.min, tzinfo=timezone.utc
        )
        calendar_week_end = datetime.combine(
            today, time.min, tzinfo=timezone.utc
        ) + timedelta(days=1)
        this_week_days = await ScorecardService._get_active_days_in_range(
            tenant_name, calendar_week_start, calendar_week_end
        )

        # Resolve display names from a single batch seeder call (avoids an N+1 of
        # per-user seeder lookups, each of which hits the DB/S3).
        name_map = await ScorecardService._build_name_map_async(tenant_name)

        entries = []
        for row in rows:
            metrics_breakdown, base_points = ScorecardService._score_counts(row)
            name = ScorecardService._resolve_name(
                name_map,
                provider_user_id=row["provider_user_id"],
                first_name=row["first_name"],
                last_name=row["last_name"],
                email_id=row["email_id"],
            )
            user_streaks = streak_map.get(row["user_id"], {})
            weekly_bonus = ScorecardService._compute_full_week_bonus(
                active_days_in_range.get(row["user_id"], set()),
                start_date,
                end_date,
            )
            this_week = ScorecardService._compute_weekly_streak(
                this_week_days.get(row["user_id"], set()),
                calendar_week_monday,
                today,
            )
            entries.append(
                {
                    "userId": row["user_id"] or row["provider_user_id"],
                    "name": name,
                    "totalPoints": base_points + weekly_bonus,
                    "weeklyBonusPoints": weekly_bonus,
                    "thisWeek": this_week,
                    "currentStreak": user_streaks.get("current", 0),
                    "maxStreak": user_streaks.get("max", 0),
                    "closedLoops": ScorecardService._closed_loop_summary(row),
                    "metrics": metrics_breakdown,
                    "metadata": {"persona": row["persona"], "ta": row["ta"]},
                }
            )

        # Rank by total points desc, ties broken by name asc.
        entries.sort(key=lambda e: (-e["totalPoints"], (e["name"] or "").lower()))
        for index, entry in enumerate(entries, start=1):
            entry["rank"] = index

        # Re-order keys so rank leads each entry.
        leaderboard = [
            {
                "rank": entry["rank"],
                "userId": entry["userId"],
                "name": entry["name"],
                "totalPoints": entry["totalPoints"],
                "weeklyBonusPoints": entry["weeklyBonusPoints"],
                "thisWeek": entry["thisWeek"],
                "currentStreak": entry["currentStreak"],
                "maxStreak": entry["maxStreak"],
                "closedLoops": entry["closedLoops"],
                "metrics": entry["metrics"],
                "metadata": entry["metadata"],
            }
            for entry in entries
        ]

        total_users = len(leaderboard)
        if limit is not None:
            leaderboard = leaderboard[:limit]

        return {
            "version": ACTIVITY_POINTS_CONFIG["version"],
            "period": {
                "startDate": start_date.isoformat(),
                "endDate": end_date.isoformat(),
            },
            "totalUsers": total_users,
            "leaderboard": leaderboard,
        }

    @staticmethod
    async def get_filter_options(tenant_name: str) -> dict:
        """Return the persona and therapeutic-area options for a tenant's
        filters (``ScorecardRepository.get_filter_options``)."""
        async with async_transaction() as db:
            return await ScorecardRepository(db).get_filter_options(tenant_name)

    @staticmethod
    def _score_counts(counts: dict) -> tuple[list[dict], int]:
        """Map raw counts to the scoring config. Returns (breakdown, total_points)."""
        metrics_out = []
        total_points = 0
        for metric in ACTIVITY_POINTS_CONFIG["metrics"]:
            key = metric["key"]
            count = counts.get(key, 0)
            points_per_unit = metric["points_per_unit"]
            enabled = metric["enabled"]
            points = count * points_per_unit if enabled else 0
            if enabled:
                total_points += points
            metrics_out.append(
                {
                    "key": key,
                    "label": metric["label"],
                    "count": count,
                    "pointsPerUnit": points_per_unit,
                    "points": points,
                    "enabled": enabled,
                }
            )
        return metrics_out, total_points

    @staticmethod
    def _closed_loop_summary(counts: dict) -> dict:
        """The {total, onTime, prepped} closed-loop counts from a counts dict."""
        return {
            "total": counts.get("closed_loop", 0),
            "onTime": counts.get("closed_loop_on_time", 0),
            "prepped": counts.get("closed_loop_prepped", 0),
        }

    @staticmethod
    def _compute_weekly_quests(counts: dict, week_start: date) -> dict:
        """Progress on WEEKLY_QUESTS from the current calendar week's counts."""
        items = []
        for quest in WEEKLY_QUESTS:
            progress = sum(counts.get(key, 0) for key in quest["count_keys"])
            target = quest["target"]
            items.append(
                {
                    "key": quest["key"],
                    "label": quest["label"],
                    "progress": min(progress, target),
                    "target": target,
                    "complete": progress >= target,
                }
            )
        return {
            "weekStart": week_start.isoformat(),
            "completed": sum(1 for item in items if item["complete"]),
            "total": len(items),
            "items": items,
        }

    @staticmethod
    def _build_name_map(tenant_name: str) -> dict[str, str]:
        """Build a {provider_user_id(lower) -> full_name} map from one seeder call.

        Runs synchronously (DB/S3); call via asyncio.to_thread. Best-effort:
        returns an empty map on any failure so callers fall back to DB columns.
        """
        name_map: dict[str, str] = {}
        try:
            seeder = client_user_directory(tenant_name)
            all_data = seeder.get_all_user_data() or {}
        except Exception:  # noqa: BLE001 - name enrichment is best-effort
            return name_map

        for entry in all_data.values():
            if not isinstance(entry, dict):
                continue
            pid = (
                str(entry.get("provider_user_id") or entry.get("unix_id") or "")
                .strip()
                .lower()
            )
            if not pid:
                continue
            first = str(entry.get("first_name") or "").strip()
            last = str(entry.get("last_name") or "").strip()
            full_name = f"{first} {last}".strip()
            if full_name:
                name_map[pid] = full_name
        return name_map

    @staticmethod
    async def _build_name_map_async(tenant_name: str) -> dict[str, str]:
        """Async sibling of _build_name_map.

        Resolves display names from a single native-async seeder call.
        Best-effort: returns an empty map on any failure so callers fall
        back to DB columns.
        """
        name_map: dict[str, str] = {}
        try:
            seeder = client_user_directory(tenant_name)
            all_data = await seeder.get_all_user_data_async() or {}
        except Exception:  # noqa: BLE001 - name enrichment is best-effort
            return name_map

        for entry in all_data.values():
            if not isinstance(entry, dict):
                continue
            pid = (
                str(entry.get("provider_user_id") or entry.get("unix_id") or "")
                .strip()
                .lower()
            )
            if not pid:
                continue
            first = str(entry.get("first_name") or "").strip()
            last = str(entry.get("last_name") or "").strip()
            full_name = f"{first} {last}".strip()
            if full_name:
                name_map[pid] = full_name
        return name_map

    @staticmethod
    def _resolve_name(
        name_map: dict[str, str],
        provider_user_id: str | None,
        first_name: str | None,
        last_name: str | None,
        email_id: str | None,
    ) -> str:
        """Resolve a display name: seeder map -> users table -> provider_user_id/email.

        Pure in-memory lookup (no I/O). users.first_name/last_name are frequently
        NULL in production, so the seeder map is preferred when available.
        """
        raw_provider_user_id = str(provider_user_id or "").strip()
        seeded = name_map.get(raw_provider_user_id.lower())
        if seeded:
            return seeded

        first = (first_name or "").strip()
        last = (last_name or "").strip()
        full_name = f"{first} {last}".strip()
        if full_name:
            return full_name
        return raw_provider_user_id or (email_id or "").strip()

    @staticmethod
    def map_v2_crm_status(status: str | None) -> str | None:
        """Map a crm_call_records status onto the v1 drafted/submitted words.

        SUBMITTED counts as submitted. SAVED, DRAFT, PROCESSING and PLANNED
        count as drafted. FAILED and unknown values do not count. The SQL CASE
        in ``_effective_crm_status_expr`` must stay aligned with this.
        """
        if status is None or not str(status).strip():
            return None
        normalized = str(status).strip().upper()
        if normalized == "SUBMITTED":
            return "submitted"
        if normalized in _V2_CRM_DRAFTED_STATUSES:
            return "drafted"
        return None

    @staticmethod
    def effective_crm_logging_status(
        v1_status: str | None, v2_status: str | None
    ) -> str | None:
        """Prefer the v1 sessions column when set; otherwise the mapped v2 status."""
        if v1_status:
            return v1_status
        return ScorecardService.map_v2_crm_status(v2_status)

    @staticmethod
    async def _get_per_user_counts(
        tenant_name: str,
        start_dt: datetime,
        end_dt: datetime,
        persona: str | None = None,
        ta: str | None = None,
    ) -> list[dict]:
        """Per-user activity counts for every user in the tenant
        (``ScorecardRepository._get_per_user_counts``)."""
        restrict = ScorecardService._restrict_to_rep_role()
        text_run_enabled = ScorecardService._text_run_enabled()
        async with async_transaction() as db:
            return await ScorecardRepository(db)._get_per_user_counts(
                tenant_name,
                start_dt,
                end_dt,
                persona=persona,
                ta=ta,
                restrict_to_rep_role=restrict,
                text_run_enabled=text_run_enabled,
            )

    # ------------------------------------------------------------------
    # Streak
    # ------------------------------------------------------------------

    @staticmethod
    async def _get_streaks(tenant_name: str) -> dict[str, dict[str, int]]:
        """Compute each user's current and max weekday-only usage streaks (and
        unused streak saves) from their active days
        (``ScorecardRepository._get_streak_active_days``).

        Returns {auth_broker_sub -> {"current": int, "max": int, "savesLeft": int}}.
        """
        restrict = ScorecardService._restrict_to_rep_role()
        async with async_transaction() as db:
            active_days = await ScorecardRepository(db)._get_streak_active_days(
                tenant_name, restrict_to_rep_role=restrict
            )

        today = datetime.now(timezone.utc).date()
        streaks = {}
        for uid, days in active_days.items():
            current, saves_left = ScorecardService._compute_streak_state(days, today)
            streaks[uid] = {
                "current": current,
                "max": ScorecardService._compute_max_streak(days),
                "savesLeft": saves_left,
            }
        return streaks

    @staticmethod
    async def _get_active_days_in_range(
        tenant_name: str,
        start_dt: datetime,
        end_dt: datetime,
    ) -> dict[str, set[date]]:
        """Return {auth_broker_sub -> set of active dates} within [start_dt, end_dt)
        (``ScorecardRepository._get_active_days_in_range``)."""
        restrict = ScorecardService._restrict_to_rep_role()
        async with async_transaction() as db:
            return await ScorecardRepository(db)._get_active_days_in_range(
                tenant_name, start_dt, end_dt, restrict_to_rep_role=restrict
            )

    @staticmethod
    async def _get_user_active_days_in_range(
        user_id: str,
        start_dt: datetime,
        end_dt: datetime,
    ) -> set[date]:
        """Return the set of active dates for one user (by author sub) in a window."""
        async with async_transaction() as db:
            return await ScorecardRepository(db)._get_user_active_days_in_range(
                user_id, start_dt, end_dt
            )

    @staticmethod
    def _prev_weekday(d: date) -> date:
        """Return the weekday immediately before `d` (skipping Sat/Sun)."""
        d -= timedelta(days=1)
        while d.weekday() >= 5:  # 5=Sat, 6=Sun
            d -= timedelta(days=1)
        return d

    @staticmethod
    def _next_weekday(d: date) -> date:
        """Return the weekday immediately after `d` (skipping Sat/Sun)."""
        d += timedelta(days=1)
        while d.weekday() >= 5:
            d += timedelta(days=1)
        return d

    @staticmethod
    def _iso_week(d: date) -> tuple[int, int]:
        iso_year, iso_week, _ = d.isocalendar()
        return iso_year, iso_week

    @staticmethod
    def _compute_streak_state(
        active_dates: set[date], reference_date: date
    ) -> tuple[int, int]:
        """(current streak, saves left this week) as of `reference_date`.

        Anchors at the latest weekday on/before `reference_date`; if it has no
        activity yet it is treated as pending, not missed. Walking backwards,
        a missed weekday is saved only when the weekday before it is active
        and its week has a save left, so a save always bridges a one-day gap.
        """
        reference_week = ScorecardService._iso_week(reference_date)
        weekdays = {d for d in active_dates if d.weekday() < 5}
        if not weekdays:
            return 0, STREAK_SAVES_PER_WEEK

        cursor = reference_date
        while cursor.weekday() >= 5:
            cursor -= timedelta(days=1)
        if cursor not in weekdays:
            cursor = ScorecardService._prev_weekday(cursor)

        streak = 0
        saves_used: dict[tuple[int, int], int] = {}
        while True:
            if cursor in weekdays:
                streak += 1
                cursor = ScorecardService._prev_weekday(cursor)
                continue
            week = ScorecardService._iso_week(cursor)
            before = ScorecardService._prev_weekday(cursor)
            if before in weekdays and saves_used.get(week, 0) < STREAK_SAVES_PER_WEEK:
                saves_used[week] = saves_used.get(week, 0) + 1
                cursor = before
                continue
            break

        saves_left = STREAK_SAVES_PER_WEEK - saves_used.get(reference_week, 0)
        return streak, saves_left

    @staticmethod
    def _compute_current_streak(active_dates: set[date], reference_date: date) -> int:
        """Current weekday streak; see `_compute_streak_state` for the rules."""
        return ScorecardService._compute_streak_state(active_dates, reference_date)[0]

    @staticmethod
    def _compute_max_streak(active_dates: set[date]) -> int:
        """Longest weekday run in the user's full history, counting active days.

        Weekend activity is ignored; weekends never break a run (Fri -> Mon is
        consecutive). A single missed weekday is bridged by a streak save, at
        most STREAK_SAVES_PER_WEEK per week, matching `_compute_streak_state`.
        """
        weekdays = sorted(d for d in active_dates if d.weekday() < 5)
        if not weekdays:
            return 0

        best = 1
        run = 1
        saves_used: dict[tuple[int, int], int] = {}
        for prev, current in zip(weekdays, weekdays[1:]):
            gap_day = ScorecardService._next_weekday(prev)
            week = ScorecardService._iso_week(gap_day)
            if current == gap_day:
                run += 1
            elif (
                current == ScorecardService._next_weekday(gap_day)
                and saves_used.get(week, 0) < STREAK_SAVES_PER_WEEK
            ):
                saves_used[week] = saves_used.get(week, 0) + 1
                run += 1
            else:
                run = 1
                saves_used = {}
            best = max(best, run)
        return best

    @staticmethod
    def _compute_full_week_bonus(
        active_dates: set[date],
        start_date: date,
        end_date: date,
    ) -> int:
        """Bonus points for each complete Mon-Fri week within the date range.

        A week qualifies only if all five of its weekdays (Mon-Fri) fall inside
        the inclusive [start_date, end_date] range and each was active. Each
        qualifying week is worth +2 points. Weekends are ignored.
        """
        weekdays = {
            d for d in active_dates if d.weekday() < 5 and start_date <= d <= end_date
        }
        if not weekdays:
            return 0

        weeks: dict[tuple[int, int], set[date]] = {}
        for d in weekdays:
            iso_year, iso_week, _ = d.isocalendar()
            weeks.setdefault((iso_year, iso_week), set()).add(d)

        full_weeks = 0
        for (iso_year, iso_week), days in weeks.items():
            monday = date.fromisocalendar(iso_year, iso_week, 1)
            week_weekdays = [monday + timedelta(days=offset) for offset in range(5)]
            in_range = all(start_date <= wd <= end_date for wd in week_weekdays)
            all_active = all(wd in days for wd in week_weekdays)
            if in_range and all_active:
                full_weeks += 1
        return full_weeks * 2

    @staticmethod
    def _compute_weekly_streak(
        active_dates: set[date],
        start_date: date,
        end_date: date,
    ) -> dict:
        """Weekday (Mon-Fri) activity progress within [start_date, end_date], e.g. 4/5.

        Counts the distinct active weekdays in the inclusive window against a
        fixed target of 5 (a working week). Weekends are ignored. `complete` is
        True once all five weekdays are active.

        Works for both a current calendar week (`start_date` = Monday,
        `end_date` = today) and a rolling 7-day window (any 7-day span contains
        exactly five weekdays).
        """
        active = 0
        cursor = start_date
        while cursor <= end_date:
            if cursor.weekday() < 5 and cursor in active_dates:
                active += 1
            cursor += timedelta(days=1)
        return {"active": active, "target": 5, "complete": active == 5}

    # ------------------------------------------------------------------
    # Personal metadata
    # ------------------------------------------------------------------

    @staticmethod
    async def get_personal_metadata(
        tenant_name: str,
        user_auth_broker_sub: str,
        user_role_name: str | None,
        skip_role_gate: bool = False,
    ) -> dict:
        """Return the logged-in user's own activity breakdown and streak.

        Covers three windows with an identical `{totalPoints, metrics}` shape:
        `today`, the rolling past 7 days (`pastWeek`), and the current calendar
        week (`thisWeek`). `pastWeek` and `thisWeek` additionally carry a
        `weeklyStreak` (X/5 weekday progress) object. Every window carries
        `closedLoops`; `weeklyQuests` tracks the current calendar week and
        `streakSavesLeft` the unused streak saves. Internal (non-"user" role)
        accounts get empty data, since personal metadata is a rep-facing feature.

        ``skip_role_gate`` is set when HQ is viewing a selected rep: the caller's
        role is not the rep's, so the non-user short-circuit must not apply.
        """
        if (
            not skip_role_gate
            and user_role_name != "user"
            and ScorecardService._restrict_to_rep_role()
        ):
            return dict(EMPTY_PERSONAL_METADATA)

        today = datetime.now(timezone.utc).date()
        today_start = datetime.combine(today, time.min, tzinfo=timezone.utc)
        today_end = today_start + timedelta(days=1)
        # Rolling 7-day window inclusive of today.
        week_start = datetime.combine(
            today - timedelta(days=6), time.min, tzinfo=timezone.utc
        )
        # Current calendar week (Monday-start) for the X/5 progress.
        calendar_week_monday = today - timedelta(days=today.weekday())
        calendar_week_start = datetime.combine(
            calendar_week_monday, time.min, tzinfo=timezone.utc
        )

        today_counts = await ScorecardService._get_single_user_counts(
            user_auth_broker_sub, today_start, today_end, tenant_name=tenant_name
        )
        week_counts = await ScorecardService._get_single_user_counts(
            user_auth_broker_sub, week_start, today_end, tenant_name=tenant_name
        )
        this_week_counts = await ScorecardService._get_single_user_counts(
            user_auth_broker_sub,
            calendar_week_start,
            today_end,
            tenant_name=tenant_name,
        )

        today_breakdown, today_total = ScorecardService._score_counts(today_counts)
        week_breakdown, week_total = ScorecardService._score_counts(week_counts)
        this_week_breakdown, this_week_total = ScorecardService._score_counts(
            this_week_counts
        )

        streak_map = await ScorecardService._get_streaks(tenant_name)
        user_streaks = streak_map.get(user_auth_broker_sub, {})

        # weeklyStreak (X/5 weekday progress) for each window.
        past_week_active_days = await ScorecardService._get_user_active_days_in_range(
            user_auth_broker_sub, week_start, today_end
        )
        this_week_active_days = await ScorecardService._get_user_active_days_in_range(
            user_auth_broker_sub, calendar_week_start, today_end
        )
        past_week_streak = ScorecardService._compute_weekly_streak(
            past_week_active_days, today - timedelta(days=6), today
        )
        this_week_streak = ScorecardService._compute_weekly_streak(
            this_week_active_days, calendar_week_monday, today
        )

        persona = await ScorecardService._get_user_persona(user_auth_broker_sub)

        loops = ScorecardService._closed_loop_summary
        return {
            "today": {
                "totalPoints": today_total,
                "metrics": today_breakdown,
                "closedLoops": loops(today_counts),
            },
            "pastWeek": {
                "totalPoints": week_total,
                "metrics": week_breakdown,
                "closedLoops": loops(week_counts),
                "weeklyStreak": past_week_streak,
            },
            "thisWeek": {
                "totalPoints": this_week_total,
                "metrics": this_week_breakdown,
                "closedLoops": loops(this_week_counts),
                "weeklyStreak": this_week_streak,
            },
            "currentStreak": user_streaks.get("current", 0),
            "maxStreak": user_streaks.get("max", 0),
            "streakSavesLeft": user_streaks.get("savesLeft", STREAK_SAVES_PER_WEEK),
            "weeklyQuests": ScorecardService._compute_weekly_quests(
                this_week_counts, calendar_week_monday
            ),
            "metadata": {"persona": persona},
        }

    @staticmethod
    async def _get_user_persona(user_auth_broker_sub: str) -> str | None:
        """Return the user's tenant persona_code, or None if unmapped."""
        async with async_transaction() as db:
            return await ScorecardRepository(db)._get_user_persona(user_auth_broker_sub)

    @staticmethod
    async def _get_single_user_counts(
        user_id: str,
        start_dt: datetime,
        end_dt: datetime,
        tenant_name: str | None = None,
    ) -> dict:
        """Aggregate activity counts for one user (by author sub) in a window
        (``ScorecardRepository._get_single_user_counts``)."""
        text_run_enabled = ScorecardService._text_run_enabled()
        async with async_transaction() as db:
            return await ScorecardRepository(db)._get_single_user_counts(
                user_id,
                start_dt,
                end_dt,
                tenant_name,
                text_run_enabled=text_run_enabled,
            )

    # ------------------------------------------------------------------
    # Public reuse surface (rep_dashboard consumes these; keep signatures
    # stable so we do not have to duplicate the queries).
    # ------------------------------------------------------------------

    @staticmethod
    async def get_session_counts_for_user(
        user_auth_broker_sub: str,
        start_dt: datetime,
        end_dt: datetime,
    ) -> dict:
        """Public wrapper: session/run counts for one rep in ``[start_dt, end_dt)``.

        Same shape as ``_get_single_user_counts`` — used by ``rep_dashboard`` to
        power the "My Harness Usage" tiles without redefining the query.
        """
        return await ScorecardService._get_single_user_counts(
            user_auth_broker_sub, start_dt, end_dt
        )

    @staticmethod
    async def get_user_persona(user_auth_broker_sub: str) -> str | None:
        """Public wrapper: resolve the rep's persona_code, or None if unmapped."""
        return await ScorecardService._get_user_persona(user_auth_broker_sub)

    @staticmethod
    def is_rep_role_restricted() -> bool:
        """Public wrapper: whether the current env restricts activity surfaces
        to ``role='user'`` reps only. True only in ``prod``; False in dev/QA/
        local so non-rep accounts can exercise the endpoints during testing."""
        return ScorecardService._restrict_to_rep_role()
