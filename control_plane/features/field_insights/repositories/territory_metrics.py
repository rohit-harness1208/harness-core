"""Read queries for the persona-specific My Territory metrics.

These back the per-persona list metrics added on top of the original tiles:

- Recent publications (HCP + topic) — ecosystem-scoped (MSL/TLL).
- Recent congress activity (HCP + medical event, from crm-link data) —
  ecosystem-scoped (MSL/TLL) or alignment-scoped (TAM).
- Recent NBA alerts, top N most recent (TAM, alignment-scoped).
- HCPs not interacted with in the last N days — ecosystem- or alignment-scoped.

Scoping model:
- **Alignment** (TAM): HCPs aligned to the rep via ``field_hcp_alignment``
  (``user_id`` -> ``users.provider_user_id``).
- **Ecosystem** (MSL/TLL): HCPs whose ``hcp.ecosystem_name`` is one of the
  rep's persona-mapped ecosystems (resolved via the structured-data provider's
  ``_resolve_persona_ecosystems``). Ecosystem data is fully populated for all
  personas.

All functions are synchronous (psycopg2) — call them via ``asyncio.to_thread``
from the async service. Time window is the trailing period ``[now - window,
now]`` (default 1 month for content; ``days`` for the not-interacted metric).

Copied from ``rep_dashboard/services/territory_metrics_repo.py`` (a repository
that lived in a services folder). Changes: functions became methods of
``TerritoryMetricsRepository``, which is given the caller's ``Session`` (reads
only, same SQL; the service runs each call in its own transaction, as each old
function opened its own session). These are client tables (data plane later);
the tenant id is looked up with tenancy's copy of ``get_tenant_id_by_name``
and the persona ecosystems still with ``libs.structured_data``.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
from libs.logging.logging import get_logger
from sqlalchemy import text
from sqlalchemy.orm import Session

from control_plane.tenancy import get_tenant_id_by_name

logger = get_logger(__name__)

DEFAULT_CONTENT_WINDOW = "1 month"


def _tenant_uuid(tenant: str):
    return get_tenant_id_by_name(tenant)


class TerritoryMetricsRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def resolve_ecosystem_names(
        self, provider_user_id: str, tenant: str, persona: str
    ) -> list[str]:
        """The rep's persona-mapped ecosystem names (for ecosystem scoping)."""
        from libs.structured_data.provider import _resolve_persona_ecosystems

        session = self._session
        _codes, names = _resolve_persona_ecosystems(
            provider_user_id, tenant, session, persona=persona
        )
        return names or []

    def _rows(self, sql: str, params: dict) -> list[dict]:
        session = self._session
        return [dict(r._mapping) for r in session.execute(text(sql), params)]

    # ---------------------------------------------------------------------------
    # Recent publications (ecosystem-scoped)
    # ---------------------------------------------------------------------------

    def recent_publications_by_ecosystem(
        self,
        tenant: str,
        ecosystem_names: list[str],
        *,
        window: str = DEFAULT_CONTENT_WINDOW,
        limit: int = 5,
    ) -> list[dict]:
        """HCP + publication topic for pubs in the rep's ecosystems in the window."""
        tenant_uuid = _tenant_uuid(tenant)
        if not tenant_uuid or not ecosystem_names:
            return []
        return self._rows(
            f"""
            SELECT h.full_name AS hcp,
                   COALESCE(NULLIF(pub.topic, ''), pub.publication_title) AS topic,
                   pub.publication_date AS date
            FROM public.hcp_publication pub
            JOIN public.hcp h ON h.hcp_id = pub.hcp_id
            WHERE h.tenant_id = :tenant
              AND h.ecosystem_name = ANY(:ecos)
              AND pub.publication_date >= now() - interval '{window}'
              AND pub.publication_date <= now()
            ORDER BY pub.publication_date DESC
            LIMIT :limit
            """,
            {"tenant": tenant_uuid, "ecos": ecosystem_names, "limit": limit},
        )

    # ---------------------------------------------------------------------------
    # Recent congress activity (crm-link medical events)
    # ---------------------------------------------------------------------------

    def _recent_congress(
        self, where: str, params: dict, window: str, limit: int
    ) -> list[dict]:
        return self._rows(
            f"""
            SELECT h.full_name AS hcp,
                   COALESCE(NULLIF(me.event_name, ''), me.talk_title) AS event,
                   me.event_start_date AS date
            FROM public.hcp_medical_event me
            JOIN public.hcp h ON h.hcp_id = me.hcp_id
            {where}
              AND me.event_start_date >= now() - interval '{window}'
              AND me.event_start_date <= now()
            ORDER BY me.event_start_date DESC
            LIMIT :limit
            """,
            {**params, "limit": limit},
        )

    def recent_congress_by_ecosystem(
        self,
        tenant: str,
        ecosystem_names: list[str],
        *,
        window: str = DEFAULT_CONTENT_WINDOW,
        limit: int = 5,
    ) -> list[dict]:
        tenant_uuid = _tenant_uuid(tenant)
        if not tenant_uuid or not ecosystem_names:
            return []
        return self._recent_congress(
            "WHERE h.tenant_id = :tenant AND h.ecosystem_name = ANY(:ecos)",
            {"tenant": tenant_uuid, "ecos": ecosystem_names},
            window,
            limit,
        )

    def recent_congress_by_alignment(
        self,
        tenant: str,
        rep_provider_user_id: str,
        *,
        window: str = DEFAULT_CONTENT_WINDOW,
        limit: int = 5,
    ) -> list[dict]:
        tenant_uuid = _tenant_uuid(tenant)
        if not tenant_uuid or not rep_provider_user_id:
            return []
        return self._recent_congress(
            """
            JOIN public.field_hcp_alignment a
              ON a.hcp_id = h.hcp_id AND COALESCE(a.is_current, TRUE)
            JOIN public.users u ON u.id = a.user_id
            WHERE h.tenant_id = :tenant
              AND LOWER(u.provider_user_id) = LOWER(:rep)
            """,
            {"tenant": tenant_uuid, "rep": rep_provider_user_id},
            window,
            limit,
        )

    # ---------------------------------------------------------------------------
    # Recent NBA alerts, top N (alignment-scoped)
    # ---------------------------------------------------------------------------

    def recent_nba_by_alignment(
        self, tenant: str, rep_provider_user_id: str, *, limit: int = 5
    ) -> list[dict]:
        tenant_uuid = _tenant_uuid(tenant)
        if not tenant_uuid or not rep_provider_user_id:
            return []
        return self._rows(
            """
            SELECT h.full_name AS hcp,
                   na.alert_program_name AS program,
                   na.published_date AS date
            FROM public.hcp_nba_alerts na
            JOIN public.hcp h ON h.hcp_id = na.hcp_id
            JOIN public.field_hcp_alignment a
              ON a.hcp_id = h.hcp_id AND COALESCE(a.is_current, TRUE)
            JOIN public.users u ON u.id = a.user_id
            WHERE h.tenant_id = :tenant
              AND LOWER(u.provider_user_id) = LOWER(:rep)
            ORDER BY na.published_date DESC NULLS LAST
            LIMIT :limit
            """,
            {"tenant": tenant_uuid, "rep": rep_provider_user_id, "limit": limit},
        )

    # ---------------------------------------------------------------------------
    # HCPs not interacted with in the last N days
    # ---------------------------------------------------------------------------

    def _not_interacted_count(self, from_where: str, params: dict, days: int) -> int:
        """Distinct HCPs in scope whose most recent interaction is NULL (never) or
        older than ``days``."""
        session = self._session
        return int(
            session.execute(
                text(
                    f"""
                    WITH scoped AS (
                        SELECT DISTINCT h.hcp_id
                        {from_where}
                    ),
                    latest AS (
                        SELECT hcp_id, MAX(interaction_ts) AS last_ts
                        FROM public.hcp_interactions
                        GROUP BY hcp_id
                    )
                    SELECT COUNT(*)
                    FROM scoped s
                    LEFT JOIN latest l ON l.hcp_id = s.hcp_id
                    WHERE l.last_ts IS NULL
                       OR l.last_ts < now() - interval '{days} days'
                    """
                ),
                params,
            ).scalar()
            or 0
        )

    def not_interacted_count_by_ecosystem(
        self, tenant: str, ecosystem_names: list[str], *, days: int
    ) -> Optional[int]:
        tenant_uuid = _tenant_uuid(tenant)
        if not tenant_uuid or not ecosystem_names:
            return 0
        return self._not_interacted_count(
            """
            FROM public.hcp h
            WHERE h.tenant_id = :tenant AND h.ecosystem_name = ANY(:ecos)
            """,
            {"tenant": tenant_uuid, "ecos": ecosystem_names},
            days,
        )

    def not_interacted_count_by_alignment(
        self, tenant: str, rep_provider_user_id: str, *, days: int
    ) -> Optional[int]:
        tenant_uuid = _tenant_uuid(tenant)
        if not tenant_uuid or not rep_provider_user_id:
            return 0
        return self._not_interacted_count(
            """
            FROM public.hcp h
            JOIN public.field_hcp_alignment a
              ON a.hcp_id = h.hcp_id AND COALESCE(a.is_current, TRUE)
            JOIN public.users u ON u.id = a.user_id
            WHERE h.tenant_id = :tenant AND LOWER(u.provider_user_id) = LOWER(:rep)
            """,
            {"tenant": tenant_uuid, "rep": rep_provider_user_id},
            days,
        )

    def last_interaction_by_alignment(
        self, tenant: str, rep_provider_user_id: str
    ) -> pd.DataFrame:
        """Most recent interaction per HCP in the rep's aligned book, shaped as the
        frame the territory tiles consume (columns ``mdm_id`` / ``crm_call_datetime``).

        Aggregated in SQL (``MAX(interaction_ts)`` grouped per HCP, alignment-scoped)
        so the territory endpoint never loads the tenant's entire interaction history
        into pandas — the fix for the ``/api/rep-dashboard`` slow query
        (acme-HARNESS-BACKEND-70). HCPs with no interactions are simply absent; the
        tiles left-join and treat a missing row as "never met". ``mdm_id`` reuses the
        exact ``COALESCE(i.source_hcp_id, h.source_hcp_id)`` expression from the raw
        interactions query so it lines up with the hcp frame's ``hcp_mdm_id``.
        """
        cols = ["mdm_id", "crm_call_datetime"]
        tenant_uuid = _tenant_uuid(tenant)
        if not tenant_uuid or not rep_provider_user_id:
            return pd.DataFrame(columns=cols)
        rows = self._rows(
            """
            SELECT COALESCE(i.source_hcp_id, h.source_hcp_id) AS mdm_id,
                   TO_CHAR(MAX(i.interaction_ts) AT TIME ZONE 'UTC',
                           'YYYY-MM-DD HH24:MI:SS') AS crm_call_datetime
            FROM public.hcp h
            JOIN public.field_hcp_alignment a
              ON a.hcp_id = h.hcp_id AND COALESCE(a.is_current, TRUE)
            JOIN public.users u ON u.id = a.user_id
            JOIN public.hcp_interactions i ON i.hcp_id = h.hcp_id
            WHERE h.tenant_id = :tenant AND LOWER(u.provider_user_id) = LOWER(:rep)
            GROUP BY COALESCE(i.source_hcp_id, h.source_hcp_id)
            """,
            {"tenant": tenant_uuid, "rep": rep_provider_user_id},
        )
        return pd.DataFrame(rows, columns=cols)
