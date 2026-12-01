"""Section 3 — What My Peers Are Asking.

Field-wide, anonymized aggregates over ``public.run_categories`` (populated by
the daily categorizer's dual-write + the one-shot S3 backfill — see
``docs/rep-dashboard-section-3-implementation.md``). We only ever return
category *counts* — never a query verbatim, never a user id — which satisfies
the "peers must be aggregated / anonymized" requirement from the metrics doc.

Tiles (v1 — 3 of the 4 from the metrics doc; "peer insights shared" stays TBD):

- ``top_questions_this_week`` — top primary categories across the field, this
  calendar week, ranked by distinct runs.
- ``themes_this_month``       — top assigned categories this calendar month
  (assigned rows so multi-topic runs count under every theme they touch).
- ``fastest_growing``         — largest week-over-week rise in a primary
  category, anchored to the most recent week that has data (walks back so the
  tile isn't blank at the start of a week / while ingestion lags), guarded
  against tiny-base noise.

Persona-scoped (ENG-646): themes/fastest-growing are computed within the viewed
rep's persona cohort (tam / msl / tll), over pre-call (text/voice) runs only,
with admin/impersonation runs already excluded at categorization time. Which
widgets appear per persona is controlled by ``PERSONA_WIDGETS``. If the backing
table is missing or a query fails (e.g. the migration hasn't run yet), we
degrade to ``available: false`` rather than 500 — the FE renders that as an
empty state.

Copied from ``rep_dashboard/services/peers_service.py``. Changes: the two
queries run through ``RunCategoryCountsRepository`` (same SQL; services may
not build SQLAlchemy queries) on an ``async_transaction()`` session instead of
``AsyncSessionLocal()``; ``User`` is the auth copy.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Optional

from libs.logging.logging import get_logger

from control_plane.auth import User
from control_plane.database.engine import async_transaction
from control_plane.features.field_insights.repositories.run_categories import (
    RunCategoryCountsRepository,
)

logger = get_logger(__name__)

TOP_QUESTIONS_LIMIT = 5
THEMES_LIMIT = 10
# Ignore week-over-week growth off a base smaller than this — a 1→3 jump is
# noise, not a trend.
WOW_MIN_BASE = 3

DEFAULT_PERSONA = "tam"

# Section 3 counts pre-call runs only (text/voice), for ALL personas incl. TAM
# — post_call is excluded (ENG-646).
PRE_CALL_RUN_TYPES = ("text", "voice")

# Which Section 3 widgets are enabled per persona. Flip a flag here to
# enable/disable a widget for a persona — no other code changes needed
# (ENG-646). Unknown personas fall back to the TAM config.
PERSONA_WIDGETS = {
    "tam": {"themes_this_month": True, "fastest_growing": True},
    "msl": {"themes_this_month": True, "fastest_growing": True},
    "tll": {"themes_this_month": True, "fastest_growing": True},
}

# Last-resort default if neither the persona nor DEFAULT_PERSONA is configured
# (both widgets on). Guards against a misconfigured PERSONA_WIDGETS.
_ALL_WIDGETS_ON = {"themes_this_month": True, "fastest_growing": True}


def _widgets_for(persona: str) -> dict:
    # NB: avoid dict.get(k, PERSONA_WIDGETS[DEFAULT_PERSONA]) — the default arg
    # is evaluated eagerly and would KeyError if DEFAULT_PERSONA were absent.
    return (
        PERSONA_WIDGETS.get(persona)
        or PERSONA_WIDGETS.get(DEFAULT_PERSONA)
        or _ALL_WIDGETS_ON
    )


def _tile(
    key: str, label: str, value, *, unit: str, meta: Optional[dict] = None
) -> dict:
    tile = {"key": key, "label": label, "value": value, "unit": unit}
    if meta:
        tile["meta"] = meta
    return tile


def _week_start_utc(today: date) -> datetime:
    """Monday 00:00 UTC of ``today``'s week (matches Postgres date_trunc('week'))."""
    monday = today - timedelta(days=today.weekday())
    return datetime.combine(monday, time.min, tzinfo=timezone.utc)


def _month_start_utc(today: date) -> datetime:
    return datetime.combine(
        date(today.year, today.month, 1), time.min, tzinfo=timezone.utc
    )


def _empty_response(reason: str) -> dict:
    return {"available": False, "reason": reason, "tiles": []}


async def _category_counts(
    db,
    *,
    persona: str,
    category_type: str,
    start,
    end=None,
    limit: Optional[int] = None,
) -> list[tuple[str, int]]:
    """Distinct-run counts per category in ``[start, end)`` for a category_type.

    Scoped to ``persona`` and pre-call runs (text/voice) only. ``end=None``
    means open-ended (through now). Returns ``[(category, n), ...]`` ordered by
    count desc.
    """
    return await RunCategoryCountsRepository(db).category_counts(
        persona=persona,
        run_types=PRE_CALL_RUN_TYPES,
        category_type=category_type,
        start=start,
        end=end,
        limit=limit,
    )


async def _distinct_run_count(db, *, persona: str, start) -> int:
    """Distinct pre-call conversations (runs) for ``persona`` since ``start`` —
    the denominator for theme percentages."""
    return await RunCategoryCountsRepository(db).distinct_run_count(
        persona=persona, run_types=PRE_CALL_RUN_TYPES, start=start
    )


def _fastest_growing_tile(
    this_week: list[tuple[str, int]],
    last_week: list[tuple[str, int]],
) -> dict:
    """Largest WoW rise among primary categories, guarded against tiny bases."""
    last_map = dict(last_week)
    best = None  # (category, wow_pct, this_n, last_n)
    for category, this_n in this_week:
        last_n = last_map.get(category, 0)
        if last_n < WOW_MIN_BASE:
            continue
        wow_pct = (this_n - last_n) / last_n
        if wow_pct <= 0:
            continue
        if best is None or wow_pct > best[1]:
            best = (category, wow_pct, this_n, last_n)

    if best is None:
        return _tile(
            "fastest_growing",
            "Fastest-Growing Topic",
            None,
            unit="topic",
            meta={"minBase": WOW_MIN_BASE},
        )
    category, wow_pct, this_n, last_n = best
    return _tile(
        "fastest_growing",
        "Fastest-Growing Topic",
        category,
        unit="topic",
        meta={
            "wowPct": round(wow_pct, 4),
            "thisWeek": this_n,
            "lastWeek": last_n,
            "minBase": WOW_MIN_BASE,
        },
    )


# How far back the fastest-growing tile looks for a week with data before it
# gives up (guards an unbounded scan on an empty/sparse table).
FASTEST_GROWING_MAX_WEEKS_BACK = 12


async def _fastest_growing_recent(db, current_week_start, *, persona: str) -> dict:
    """Fastest-growing primary topic, anchored to the most recent week that has
    data. Walks back from the current week (open-ended, through now) to older
    full weeks until one yields a qualifying WoW rise, so the tile doesn't go
    blank at the start of a week or while the categorizer lags. Returns the
    standard single-topic tile, tagged with the week it used."""
    for weeks_back in range(FASTEST_GROWING_MAX_WEEKS_BACK + 1):
        w_start = current_week_start - timedelta(days=7 * weeks_back)
        w_end = (
            None
            if weeks_back == 0
            else current_week_start - timedelta(days=7 * (weeks_back - 1))
        )
        this_counts = await _category_counts(
            db, persona=persona, category_type="primary", start=w_start, end=w_end
        )
        # Walk back only past *empty* weeks (start-of-week / ingestion lag). Once
        # a week has data, that's the week we report on — even if its WoW yields
        # no topic (tiny base / only declines is a real "nothing growing", not a
        # reason to keep walking).
        if not this_counts:
            continue
        prev_counts = await _category_counts(
            db,
            persona=persona,
            category_type="primary",
            start=w_start - timedelta(days=7),
            end=w_start,
        )
        tile = _fastest_growing_tile(this_counts, prev_counts)
        tile.setdefault("meta", {}).update(
            {"weekStart": w_start.date().isoformat(), "weeksBack": weeks_back}
        )
        return tile
    # No week within the look-back window had any data → standard empty tile.
    return _fastest_growing_tile([], [])


async def get_peers(user: User, persona: str = DEFAULT_PERSONA) -> dict:  # noqa: ARG001 - user identity carried for parity with other sections
    """Return the ``What My Peers Are Asking`` payload for ``persona``'s cohort.

    Persona-scoped, anonymized, pre-call (text/voice) only. ``persona`` is the
    *viewed* rep's persona (resolved upstream from ``provider_user_id``), so an
    admin viewing a rep sees that rep's persona cohort — not their own. Which
    widgets appear is controlled per-persona by ``PERSONA_WIDGETS``.
    """
    persona = (persona or DEFAULT_PERSONA).strip().lower() or DEFAULT_PERSONA
    widgets = _widgets_for(persona)
    today = datetime.now(tz=timezone.utc).date()
    week_start = _week_start_utc(today)
    month_start = _month_start_utc(today)

    themes: list[tuple[str, int]] = []
    month_runs = 0
    fastest_growing = None
    try:
        async with async_transaction() as db:
            if widgets.get("themes_this_month"):
                themes = await _category_counts(
                    db,
                    persona=persona,
                    category_type="assigned",
                    start=month_start,
                    limit=THEMES_LIMIT,
                )
                # Denominator for theme percentages: distinct conversations this
                # month. Assigned categories are multi-label per run, so a run
                # can count under several themes — percentages are "share of
                # this month's conversations that touched the theme" and may sum
                # > 100%.
                month_runs = await _distinct_run_count(
                    db, persona=persona, start=month_start
                )
            if widgets.get("fastest_growing"):
                # Anchor fastest-growing to the most recent week with data (walk
                # back), so it isn't blank early in the week / while ingestion
                # lags.
                fastest_growing = await _fastest_growing_recent(
                    db, week_start, persona=persona
                )
    except Exception:
        # Table missing (pre-migration) or transient DB error → graceful
        # empty state instead of a 500. FE renders available:false the same way.
        logger.exception("rep-dashboard peers: aggregate query failed")
        return _empty_response("peers-query-failed")

    def _pct(n: int) -> float:
        return round(n / month_runs * 100, 1) if month_runs else 0.0

    tiles = []
    if widgets.get("themes_this_month"):
        tiles.append(
            _tile(
                "themes_this_month",
                "Most Common Discussion Themes",
                [{"category": c, "count": n, "pct": _pct(n)} for c, n in themes],
                unit="percent",
                meta={"denominator": month_runs},
            )
        )
    if widgets.get("fastest_growing") and fastest_growing is not None:
        tiles.append(fastest_growing)

    return {
        "available": True,
        "persona": persona,
        "generatedAt": datetime.now(tz=timezone.utc).isoformat(),
        "tiles": tiles,
        "meta": {
            "weekStart": week_start.date().isoformat(),
            "monthStart": month_start.date().isoformat(),
            "note": (
                "Persona-scoped anonymized category counts (pre-call text/voice "
                "only). 'Peer insights shared' (4th tile in the metrics doc) is "
                "intentionally deferred — see "
                "docs/rep-dashboard-section-3-implementation.md open questions."
            ),
        },
    }
