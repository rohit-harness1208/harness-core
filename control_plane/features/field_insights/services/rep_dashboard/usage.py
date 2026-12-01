"""Section 2 — My Harness Usage.

Reuses :class:`~analytics.dashboard.scorecard_service.ScorecardService` for
session/run counting and cohort ranking so we don't duplicate the queries. The
tiles are:

- ``sessions_this_month``   — total sessions in the current calendar month
- ``pre_call_this_week``    — "pre-call" sessions in the current calendar week
  (interpreted as text sessions per the source-of-truth taxonomy in
  ``ACTIVITY_POINTS_CONFIG``; the schema has no dedicated pre-call type)
- ``post_call_this_week``   — post-call sessions in the current calendar week
- ``adoption_vs_peers``     — percentile bucket derived from the rep's rank
  on the same-window leaderboard: Top 20% / Above Avg / Team Avg

Persona-agnostic (every rep has session activity), so tiles are always emitted
when the rep has a valid ``sub``.

Copied from ``rep_dashboard/services/usage_service.py``. Changes: ``User`` is
the auth copy; the leaderboard is read under the deployment's data tenant
(``tenant_key()``), not the user's own tenant or a fixed client name. ``ScorecardService`` is
analytics' copy, reached through ``Analytics`` (phase 7).
"""

from __future__ import annotations

import calendar
from datetime import date, datetime, time, timedelta, timezone
from typing import Optional

from libs.logging.logging import get_logger

from control_plane.auth import User
from control_plane.tenancy import tenant_key

logger = get_logger(__name__)


class ScorecardService:
    """The old ``analytics.dashboard.scorecard_service.ScorecardService`` calls
    this module makes, through analytics' public ``Analytics`` (imported when
    called: analytics reads conversations, which this feature's package does
    not need at import)."""

    @staticmethod
    async def get_session_counts_for_user(*args, **kwargs):
        from control_plane.features.analytics import Analytics

        return await Analytics().session_counts_for_user(*args, **kwargs)

    @staticmethod
    async def get_leaderboard(*args, **kwargs):
        from control_plane.features.analytics import Analytics

        return await Analytics().leaderboard(*args, **kwargs)


TOP_BUCKET_PERCENTILE = 0.80
ABOVE_AVERAGE_PERCENTILE = 0.50


def _tile(
    key: str, label: str, value, *, unit: str = "count", meta: Optional[dict] = None
) -> dict:
    tile = {"key": key, "label": label, "value": value, "unit": unit}
    if meta:
        tile["meta"] = meta
    return tile


def _month_range_utc(today: date) -> tuple[datetime, datetime]:
    """Inclusive-exclusive UTC datetime range covering ``today``'s month."""
    start = datetime.combine(
        date(today.year, today.month, 1), time.min, tzinfo=timezone.utc
    )
    last_day = calendar.monthrange(today.year, today.month)[1]
    end_of_month = date(today.year, today.month, last_day)
    end = datetime.combine(end_of_month, time.min, tzinfo=timezone.utc) + timedelta(
        days=1
    )
    return start, end


def _current_week_range_utc(today: date) -> tuple[datetime, datetime]:
    """Inclusive-exclusive UTC datetime range for the current calendar week
    (Monday-start, matching ScorecardService's convention)."""
    monday = today - timedelta(days=today.weekday())
    start = datetime.combine(monday, time.min, tzinfo=timezone.utc)
    end = datetime.combine(today, time.min, tzinfo=timezone.utc) + timedelta(days=1)
    return start, end


def _bucket_from_percentile(percentile: float) -> str:
    if percentile >= TOP_BUCKET_PERCENTILE:
        return "Top 20%"
    if percentile >= ABOVE_AVERAGE_PERCENTILE:
        return "Above Avg"
    return "Team Avg"


def _empty_response(reason: str) -> dict:
    return {"available": False, "reason": reason, "tiles": []}


async def get_usage(
    user: User, *, persona: Optional[str] = None, sub_override: Optional[str] = None
) -> dict:
    """Return the ``My Harness Usage`` payload.

    Defaults to the caller's own activity (``user.sub``). ``sub_override`` — the
    ``auth_broker_sub`` of a specific rep — scopes the counts + leaderboard rank
    to that rep instead (HQ/admin viewing a rep; the caller/authorization is
    gated upstream). Only reflects activity the rep authored under their own
    login, since all activity is keyed on the author sub.

    ``persona`` (when provided) scopes the adoption leaderboard so the rep is
    ranked within their own persona cohort (e.g. TAM vs the ~75 TAMs) rather
    than the whole tenant.
    """
    sub = (sub_override or user.sub or "").strip()
    if not sub:
        return _empty_response("no-user-sub")

    tenant = tenant_key()

    today = datetime.now(tz=timezone.utc).date()
    month_start, month_end = _month_range_utc(today)

    # All usage tiles are month-to-date (the week window was dropped: it was
    # frequently zero early in the week, and a monthly view reads better).
    month_counts = await ScorecardService.get_session_counts_for_user(
        sub, month_start, month_end
    )

    total_sessions_this_month = (
        int(month_counts.get("text_session", 0))
        + int(month_counts.get("voice_session", 0))
        + int(month_counts.get("post_call", 0))
    )

    tiles: list[dict] = [
        _tile(
            "sessions_this_month",
            "Total Sessions This Month",
            total_sessions_this_month,
            unit="sessions",
            meta={
                "textSessions": int(month_counts.get("text_session", 0)),
                "voiceSessions": int(month_counts.get("voice_session", 0)),
                "postCallSessions": int(month_counts.get("post_call", 0)),
            },
        ),
        _tile(
            "pre_call_this_month",
            "Pre-Call Sessions This Month",
            int(month_counts.get("text_session", 0)),
            unit="sessions",
            meta={"note": "text sessions month-to-date"},
        ),
        _tile(
            "post_call_this_month",
            "Post-Call Notes This Month",
            int(month_counts.get("post_call", 0)),
            unit="sessions",
            meta={
                "crmDrafted": int(month_counts.get("crm_drafted", 0)),
                "crmSubmitted": int(month_counts.get("crm_submitted", 0)),
            },
        ),
    ]

    adoption = await _adoption_bucket(
        tenant=tenant,
        user_sub=sub,
        window_start=month_start.date(),
        window_end=(month_end - timedelta(days=1)).date(),
        persona=persona,
    )
    if adoption is not None:
        tiles.append(adoption)

    return {
        "available": True,
        "tiles": tiles,
        "meta": {
            "monthStart": month_start.date().isoformat(),
        },
    }


async def _adoption_bucket(
    *,
    tenant: str,
    user_sub: str,
    window_start: date,
    window_end: date,
    persona: Optional[str] = None,
) -> Optional[dict]:
    """Compute the rep's adoption bucket vs peers for the given window.

    Uses ``ScorecardService.get_leaderboard`` (limit=None → full cohort) so we
    have the rep's rank and the total user count. When ``persona`` is given the
    cohort is narrowed to same-persona peers (e.g. a TAM ranks within the ~75
    TAMs, not all tenant users), which is what "adoption vs peers" should mean.
    If the leaderboard call fails, or the caller isn't in the (persona) cohort,
    returns None and the tile is omitted rather than shown misleadingly.
    """
    try:
        leaderboard = await ScorecardService.get_leaderboard(
            tenant_name=tenant,
            start_date=window_start,
            end_date=window_end,
            limit=None,
            persona=persona,
        )
    except Exception:  # pragma: no cover - defensive
        logger.exception("adoption bucket: leaderboard fetch failed")
        return None

    entries = leaderboard.get("leaderboard") or []
    total_users = int(leaderboard.get("totalUsers") or 0)
    if total_users == 0:
        return None

    my_entry = next(
        (e for e in entries if (e.get("userId") or "").strip() == user_sub),
        None,
    )
    if my_entry is None:
        return None

    rank = int(my_entry.get("rank") or 0)
    if rank <= 0:
        return None

    # Percentile: fraction of the cohort you beat OR tie (with self counted
    # in the denominator). Rank 1 of 10 → 0.9; rank 10 of 10 → 0.0.
    percentile = (total_users - rank) / total_users if total_users > 1 else 1.0
    bucket = _bucket_from_percentile(percentile)

    return _tile(
        "adoption_vs_peers",
        "Adoption vs Peers",
        bucket,
        unit="bucket",
        meta={
            "rank": rank,
            "totalUsers": total_users,
            "percentile": round(percentile, 4),
            "totalPoints": int(my_entry.get("totalPoints") or 0),
            "windowStart": window_start.isoformat(),
            "windowEnd": window_end.isoformat(),
        },
    )
