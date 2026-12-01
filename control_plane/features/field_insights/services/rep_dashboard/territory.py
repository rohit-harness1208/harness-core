"""Section 1 — My Territory.

Persona-adaptive tiles derived from the persona-scoped structured frames
(:mod:`libs.structured_data.provider`). The two-layer gating model from the
metrics doc is implemented as:

1. Row scope: ``get_hcp_dataframe(user_id, persona=...)`` etc. already scope to
   the calling rep's own book, so every tile aggregates over the same base set
   without per-tile row logic.
2. Tile gating: reuses the persona predicates from
   the client's prompt config (``libs.tenant_configs.<client>.prompts._config``)
   — a tile is emitted iff every
   column/block it needs is permitted for the persona; otherwise it is omitted
   from the response (not returned with a null value).

Tenant-agnostic at the transport layer, tenant-aware in the frame providers.
Only sync pandas work runs on the event loop worker (via ``asyncio.to_thread``)
so long DB reads do not block the loop.

Copied from ``rep_dashboard/services/territory_service.py``. Changes: the
metric reads go through ``TerritoryMetricsRepository`` (``metrics_repo`` keeps
the old function names, one transaction each); ``User`` is the auth copy; metrics
are read under the deployment's data tenant (``tenant_key()``), not the
user's own tenant or a fixed client name. The persona frames still come from
``libs.structured_data`` (data plane later).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd
from libs.logging.logging import get_logger
from libs.structured_data.provider import (
    get_hcp_dataframe,
    get_nba_dataframe,
)

from control_plane.auth import User
from control_plane.database.engine import transaction
from control_plane.features.field_insights.repositories.territory_metrics import (
    TerritoryMetricsRepository,
)
from control_plane.tenancy import tenant_key

logger = get_logger(__name__)


class _MetricsRepo:
    """The old ``territory_metrics_repo`` module's functions, one transaction
    each (each old function opened its own session)."""

    def __getattr__(self, name: str):
        def call(*args, **kwargs):
            with transaction() as db:
                return getattr(TerritoryMetricsRepository(db), name)(*args, **kwargs)

        call.__name__ = name
        return call


metrics_repo = _MetricsRepo()


# "Not interacted" recency window (per the persona-metrics requirement).
NOT_INTERACTED_DAYS = 30
HIGH_PRIORITY_OVERDUE_DAYS = 60
HIGH_PRIORITY_TIERS = ("P1", "P2")
# Trailing window for the Recent Publications tile (MSL/TLL). Wider than the
# 1-month default because publication ingestion lags by weeks — a 30-day window
# is routinely empty even when the rep's ecosystems have recent pubs.
RECENT_PUBLICATIONS_WINDOW = "180 days"
ECOSYSTEM_PERSONAS = ("msl", "tll")


def _tile(
    key: str, label: str, value, *, unit: str = "count", meta: Optional[dict] = None
) -> dict:
    tile = {"key": key, "label": label, "value": value, "unit": unit}
    if meta:
        tile["meta"] = meta
    return tile


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _parse_ts(series: pd.Series) -> pd.Series:
    """Parse the frame's string ``crm_call_datetime`` column into UTC datetimes."""
    if series is None or series.empty:
        return pd.Series([], dtype="datetime64[ns, UTC]")
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed


def _last_interaction_per_hcp(interactions_df: pd.DataFrame) -> pd.DataFrame:
    """Reduce interactions to one row per HCP with the max interaction_ts.

    Returns a DataFrame with columns ``mdm_id`` and ``last_interaction_ts``.
    HCPs with no interactions are absent — callers left-join against the
    alignment frame and treat missing as "never met".
    """
    if interactions_df is None or interactions_df.empty:
        return pd.DataFrame(columns=["mdm_id", "last_interaction_ts"])
    df = interactions_df[["mdm_id", "crm_call_datetime"]].copy()
    df["last_interaction_ts"] = _parse_ts(df["crm_call_datetime"])
    df = df.dropna(subset=["mdm_id"])
    return df.groupby("mdm_id", as_index=False)["last_interaction_ts"].max()


def _empty_response(reason: str, persona: Optional[str]) -> dict:
    return {"available": False, "reason": reason, "persona": persona, "tiles": []}


async def get_territory(
    user: User,
    *,
    persona: Optional[str],
    rep: Optional[str] = None,
) -> dict:
    """Return the ``My Territory`` payload (persona-adaptive).

    - **TAM** — the commercial tiles (aligned HCPs, not-interacted, P1 overdue,
      territory opportunity, open NBA) plus recent-NBA and recent-congress
      lists, all **alignment**-scoped (to ``rep``'s book when an HQ views a
      rep, else the caller's).
    - **MSL / TLL** — **ecosystem**-scoped content only: HCPs not interacted in
      30 days, recent publications, recent congress activity (across the rep's
      ecosystems). No commercial tiles.

    ``rep`` (a ``provider_user_id``) targets a specific rep (HQ "view a rep");
    authorization is enforced upstream, so the caller-role gate applies only to
    the self view.
    """
    normalized_persona = (persona or "tam").strip().lower() or "tam"
    rep_scope = (rep or "").strip() or None

    provider_user_id = rep_scope or (user.provider_user_id or "").strip()
    if not provider_user_id:
        return _empty_response("no-provider-user-id", normalized_persona)

    tenant = tenant_key()

    if normalized_persona in ECOSYSTEM_PERSONAS:
        return await _ecosystem_territory(provider_user_id, tenant, normalized_persona)
    return await _alignment_territory(
        provider_user_id, tenant, normalized_persona, rep_scope
    )


async def _alignment_territory(
    provider_user_id: str,
    tenant: str,
    persona: str,
    rep_scope: Optional[str],
) -> dict:
    """TAM view: commercial frame tiles (alignment-scoped) + recent NBA/congress."""
    hcp_df, interactions_df, nba_df = await asyncio.gather(
        asyncio.to_thread(get_hcp_dataframe, provider_user_id, tenant, None, persona),
        # One row per HCP (MAX interaction ts), aggregated in SQL — instead of
        # loading the tenant's entire interaction history into pandas. Fixes the
        # /api/rep-dashboard slow query (acme-HARNESS-BACKEND-70).
        asyncio.to_thread(
            metrics_repo.last_interaction_by_alignment, tenant, provider_user_id
        ),
        asyncio.to_thread(get_nba_dataframe, provider_user_id, tenant, None, persona),
    )

    # Scope the (tenant-wide) frame to the rep's aligned book via the ``tam``
    # column (the aligning rep). Downstream tiles aggregate over hcp_df.
    if rep_scope is not None and not hcp_df.empty and "tam" in hcp_df.columns:
        hcp_df = hcp_df[hcp_df["tam"] == rep_scope]

    # Recent NBA (top 5) + congress come from direct alignment-scoped queries.
    recent_nba, recent_congress = await asyncio.gather(
        asyncio.to_thread(
            metrics_repo.recent_nba_by_alignment, tenant, provider_user_id
        ),
        asyncio.to_thread(
            metrics_repo.recent_congress_by_alignment, tenant, provider_user_id
        ),
    )

    tiles = [
        _tile_aligned_hcps(hcp_df),
        _tile_not_met_in_days(hcp_df, interactions_df, NOT_INTERACTED_DAYS),
        _tile_high_priority_overdue(
            hcp_df, interactions_df, HIGH_PRIORITY_OVERDUE_DAYS
        ),
        _tile_territory_opportunity(hcp_df),
        _tile_open_nba_at_priority(hcp_df, nba_df),
        _tile_recent_nba(recent_nba),
        _tile_recent_congress(recent_congress),
    ]
    return {
        "available": True,
        "persona": persona,
        "tiles": tiles,
        "meta": {
            "notInteractedDays": NOT_INTERACTED_DAYS,
            "highPriorityOverdueDays": HIGH_PRIORITY_OVERDUE_DAYS,
            "highPriorityTiers": list(HIGH_PRIORITY_TIERS),
        },
    }


async def _ecosystem_territory(
    provider_user_id: str, tenant: str, persona: str
) -> dict:
    """MSL / TLL view: ecosystem-scoped content metrics only."""
    ecosystems = await asyncio.to_thread(
        metrics_repo.resolve_ecosystem_names, provider_user_id, tenant, persona
    )

    not_interacted, publications, congress = await asyncio.gather(
        asyncio.to_thread(
            metrics_repo.not_interacted_count_by_ecosystem,
            tenant,
            ecosystems,
            days=NOT_INTERACTED_DAYS,
        ),
        asyncio.to_thread(
            metrics_repo.recent_publications_by_ecosystem,
            tenant,
            ecosystems,
            window=RECENT_PUBLICATIONS_WINDOW,
        ),
        asyncio.to_thread(
            metrics_repo.recent_congress_by_ecosystem, tenant, ecosystems
        ),
    )

    tiles = [
        _tile(
            f"not_interacted_{NOT_INTERACTED_DAYS}d",
            f"HCPs Not Interacted in {NOT_INTERACTED_DAYS} Days",
            int(not_interacted or 0),
            unit="hcps",
            meta={"days": NOT_INTERACTED_DAYS, "scope": "ecosystem"},
        ),
        _tile_recent_publications(publications),
        _tile_recent_congress(congress),
    ]
    return {
        "available": True,
        "persona": persona,
        "tiles": tiles,
        "meta": {
            "notInteractedDays": NOT_INTERACTED_DAYS,
            "ecosystems": ecosystems,
        },
    }


# ---------------------------------------------------------------------------
# List-metric tiles (new per-persona metrics)
# ---------------------------------------------------------------------------


def _tile_recent_nba(rows: list[dict]) -> dict:
    """Top-N most recent NBA alerts (HCP + program)."""
    items = [{"hcp": r.get("hcp"), "program": r.get("program")} for r in (rows or [])]
    return _tile("recent_nba", "Recent NBA Alerts", items, unit="alerts")


def _tile_recent_congress(rows: list[dict]) -> dict:
    """Recent congress activity (HCP + medical event) — crm-link data."""
    items = [{"hcp": r.get("hcp"), "event": r.get("event")} for r in (rows or [])]
    return _tile("recent_congress", "Recent Congress Activity", items, unit="events")


def _tile_recent_publications(rows: list[dict]) -> dict:
    """Recent publications (HCP + topic)."""
    items = [{"hcp": r.get("hcp"), "topic": r.get("topic")} for r in (rows or [])]
    return _tile(
        "recent_publications", "Recent Publications", items, unit="publications"
    )


# ---------------------------------------------------------------------------
# Individual tiles
# ---------------------------------------------------------------------------


def _tile_aligned_hcps(hcp_df: pd.DataFrame) -> dict:
    """Number of distinct aligned HCPs in the rep's book (all personas)."""
    count = int(hcp_df["hcp_mdm_id"].dropna().nunique()) if not hcp_df.empty else 0
    return _tile(
        "aligned_hcps",
        "Aligned HCPs",
        count,
        unit="hcps",
    )


def _tile_not_met_in_days(
    hcp_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    threshold_days: int,
) -> dict:
    """HCPs in the rep's book with no interaction in the last ``threshold_days``.

    Counts HCPs whose most recent team-wide interaction is either NULL
    (never-met) or older than the threshold.
    """
    if hcp_df.empty:
        return _tile(
            f"not_met_in_{threshold_days}d",
            f"HCPs Not Seen in {threshold_days} Days",
            0,
            unit="hcps",
        )

    book = hcp_df[["hcp_mdm_id"]].dropna().drop_duplicates()
    latest = _last_interaction_per_hcp(interactions_df)
    joined = book.merge(latest, how="left", left_on="hcp_mdm_id", right_on="mdm_id")
    threshold = _now() - timedelta(days=threshold_days)
    never_met = joined["last_interaction_ts"].isna()
    stale = joined["last_interaction_ts"] < threshold
    count = int((never_met | stale).sum())
    return _tile(
        f"not_met_in_{threshold_days}d",
        f"HCPs Not Seen in {threshold_days} Days",
        count,
        unit="hcps",
    )


def _tile_high_priority_overdue(
    hcp_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    overdue_days: int,
) -> dict:
    """High-priority HCPs the rep hasn't engaged in ``overdue_days``.

    ``account_priority`` on the hcp frame carries the ``priority_tier`` from
    ``field_hcp_alignment`` (COALESCEd with site-level priority upstream).
    We consider P1 the "high-priority" bucket for this tile; overdue means
    never-met or older than the threshold.

    Persona-gated: not returned for MSL.
    """
    if hcp_df.empty:
        return _tile(
            "high_priority_overdue",
            "P1 HCPs Overdue for Engagement",
            0,
            unit="hcps",
        )

    priority = hcp_df[["hcp_mdm_id", "account_priority"]].dropna(subset=["hcp_mdm_id"])
    p1 = priority[priority["account_priority"] == "P1"].drop_duplicates("hcp_mdm_id")
    if p1.empty:
        return _tile(
            "high_priority_overdue",
            "P1 HCPs Overdue for Engagement",
            0,
            unit="hcps",
        )

    latest = _last_interaction_per_hcp(interactions_df)
    joined = p1.merge(latest, how="left", left_on="hcp_mdm_id", right_on="mdm_id")
    threshold = _now() - timedelta(days=overdue_days)
    never = joined["last_interaction_ts"].isna()
    stale = joined["last_interaction_ts"] < threshold
    count = int((never | stale).sum())
    return _tile(
        "high_priority_overdue",
        "P1 HCPs Overdue for Engagement",
        count,
        unit="hcps",
        meta={"tier": "P1", "overdueDays": overdue_days},
    )


def _tile_open_nba_at_priority(
    hcp_df: pd.DataFrame,
    nba_df: pd.DataFrame,
) -> dict:
    """Open NBA alerts at the rep's P1/P2 HCPs.

    "Open" is defined by product as ``action_taken IS NULL`` OR
    ``action_taken = 'Not Acted Upon'`` — i.e. anything the rep has not yet
    successfully closed. ``dismissed_reasons`` in this dataset is TEXT (not
    JSONB), so dismissal is treated as any non-empty, non-'NA' value.

    Persona-gated: not returned when NBA is excluded for the persona (MSL, TLL).
    """
    if hcp_df.empty or nba_df is None or nba_df.empty:
        return _tile(
            "open_nba_at_priority",
            "Open Opportunities at P1/P2 HCPs",
            0,
            unit="alerts",
            meta={"tiers": list(HIGH_PRIORITY_TIERS)},
        )

    priority = hcp_df[["hcp_mdm_id", "account_priority"]].dropna(subset=["hcp_mdm_id"])
    priority = priority[priority["account_priority"].isin(HIGH_PRIORITY_TIERS)]
    priority = priority.drop_duplicates("hcp_mdm_id")
    if priority.empty:
        return _tile(
            "open_nba_at_priority",
            "Open Opportunities at P1/P2 HCPs",
            0,
            unit="alerts",
            meta={"tiers": list(HIGH_PRIORITY_TIERS)},
        )

    open_mask_action = nba_df["action_taken"].isna() | (
        nba_df["action_taken"].astype(str).str.strip() == "Not Acted Upon"
    )
    dismissed_col = nba_df["dismissed_reasons"].astype(str).str.strip()
    not_dismissed = dismissed_col.isin(("", "NA", "None", "nan"))
    open_nba = nba_df[open_mask_action & not_dismissed]
    if open_nba.empty:
        return _tile(
            "open_nba_at_priority",
            "Open Opportunities at P1/P2 HCPs",
            0,
            unit="alerts",
            meta={"tiers": list(HIGH_PRIORITY_TIERS)},
        )
    joined = open_nba.merge(
        priority, how="inner", left_on="mdm_id", right_on="hcp_mdm_id"
    )
    return _tile(
        "open_nba_at_priority",
        "Open Opportunities at P1/P2 HCPs",
        int(len(joined)),
        unit="alerts",
        meta={"tiers": list(HIGH_PRIORITY_TIERS)},
    )


def _tile_territory_opportunity(hcp_df: pd.DataFrame) -> dict:
    """Advanced-therapy LN patient sum + count of target-site HCPs.

    Persona-gated: not returned for MSL (patient counts are commercial data).
    """
    if hcp_df.empty:
        return _tile(
            "territory_opportunity",
            "Territory Opportunity",
            0,
            unit="patients",
            meta={"targetSiteHcps": 0},
        )

    adv_col = "advanced_therapy_for_ln_patients_count"
    if adv_col in hcp_df.columns:
        adv_series = pd.to_numeric(hcp_df[adv_col], errors="coerce").fillna(0)
        adv_sum = int(adv_series.sum())
    else:
        adv_sum = 0

    if "target_site_affiliation" in hcp_df.columns:
        target = hcp_df[hcp_df["target_site_affiliation"] == "Y"]
        target_hcps = int(target["hcp_mdm_id"].dropna().nunique())
    else:
        target_hcps = 0

    return _tile(
        "territory_opportunity",
        "Territory Opportunity",
        adv_sum,
        unit="patients",
        meta={"targetSiteHcps": target_hcps},
    )
