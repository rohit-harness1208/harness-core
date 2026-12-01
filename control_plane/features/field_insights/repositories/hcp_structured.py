"""Reads of the client's structured HCP tables (hcp, hcp_alignment, metrics,
interactions, NBA alerts, publications, focus areas, medical events,
affiliations, specializations).

Copied from ``libs/database/hcp_structured_repository.py``. Each method gives
the same answer as the old function of the same name.

Changes: functions became methods of ``HcpStructuredRepository``, which is given
the caller's ``Session`` (reads only, same queries). The table classes are the
copies in ``control_plane.database.models.field_insights.hcp_structured``
(client tables that move to the data plane later, on a metadata of their own).
The tenant id is looked up with tenancy's copy of ``get_tenant_id_by_name``
(its own transaction, as the old function opened its own session; the same
alias resolution).
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from control_plane.database.models.field_insights.hcp_structured import (
    HCP,
    HCPAffiliation,
    HCPAlignment,
    HCPInteraction,
    HCPMetric,
    HCPNBAAlert,
    HCPPublication,
    HCPSpecializationMap,
    Specialization,
)
from control_plane.tenancy import get_tenant_id_by_name


def _escape_like_term(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")


def _normalize_source_hcp_ids(source_hcp_ids: list[str] | None) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for source_hcp_id in source_hcp_ids or []:
        value = str(source_hcp_id or "").strip()
        if value and value not in seen:
            seen.add(value)
            normalized.append(value)
    return normalized


def _to_dict(obj) -> dict[str, Any]:
    result = {}
    for col in obj.__table__.columns:
        val = getattr(obj, col.name)
        if isinstance(val, uuid.UUID):
            val = str(val)
        elif isinstance(val, (datetime, date)):
            val = val.isoformat()
        elif isinstance(val, Decimal):
            val = float(val)
        result[col.name] = val
    return result


class HcpStructuredRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def get_hcp_by_source_id(
        self, source_hcp_id: str, tenant_id: str
    ) -> dict[str, Any] | None:
        if not source_hcp_id or not tenant_id:
            return None

        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return None

        session = self._session
        stmt = select(HCP).where(
            HCP.source_hcp_id == source_hcp_id,
            HCP.tenant_id == tenant_uuid,
        )
        result = session.execute(stmt)
        row = result.scalar_one_or_none()
        return _to_dict(row) if row else None

    def get_hcp_alignment(self, hcp_id: str) -> list[dict[str, Any]]:
        if not hcp_id:
            return []

        session = self._session
        stmt = select(HCPAlignment).where(HCPAlignment.hcp_id == uuid.UUID(hcp_id))
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]

    def get_hcp_metrics(self, hcp_id: str) -> list[dict[str, Any]]:
        if not hcp_id:
            return []

        session = self._session
        stmt = select(HCPMetric).where(HCPMetric.hcp_id == uuid.UUID(hcp_id))
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]

    def get_hcp_interactions(
        self, hcp_id: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        if not hcp_id:
            return []

        session = self._session
        stmt = (
            select(HCPInteraction)
            .where(HCPInteraction.hcp_id == uuid.UUID(hcp_id))
            .order_by(HCPInteraction.interaction_ts.desc())
            .limit(limit)
        )
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]

    def get_hcp_nba_alerts(self, hcp_id: str, limit: int = 5) -> list[dict[str, Any]]:
        if not hcp_id:
            return []

        session = self._session
        stmt = (
            select(HCPNBAAlert)
            .where(HCPNBAAlert.hcp_id == uuid.UUID(hcp_id))
            .order_by(HCPNBAAlert.published_date.desc())
            .limit(limit)
        )
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]

    def get_hcp_publications(self, hcp_id: str, tenant_id: str) -> list[dict[str, Any]]:
        if not hcp_id or not tenant_id:
            return []

        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return []

        session = self._session
        stmt = (
            select(HCPPublication)
            .where(
                HCPPublication.tenant_id == tenant_uuid,
                HCPPublication.hcp_id == uuid.UUID(hcp_id),
            )
            .order_by(HCPPublication.publication_date.desc())
        )
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]

    def get_hcp_publications_by_source_id(
        self, source_hcp_id: str, tenant_id: str
    ) -> list[dict[str, Any]]:
        if not source_hcp_id or not tenant_id:
            return []

        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return []

        from sqlalchemy import text

        session = self._session
        result = session.execute(
            text(
                """
                SELECT DISTINCT ON (
                    COALESCE(NULLIF(p.publication_id_external, ''), p.hcp_publication_id::TEXT)
                )
                    p.hcp_publication_id,
                    p.tenant_id,
                    p.hcp_id,
                    p.publication_id_external,
                    p.publication_title,
                    p.journal_name,
                    p.publication_date,
                    p.topic,
                    p.pub_url,
                    p.is_verified_by_hcp,
                    p.is_clinical_trial,
                    p.nct_id,
                    p.trial_sponsor,
                    p.trial_phase,
                    p.trial_url,
                    p.total_coauthors,
                    pa.abstract,
                    pa.authors::TEXT        AS authors,
                    pa.mesh_terms::TEXT     AS mesh_terms,
                    pa.doi,
                    pa.pmc_id,
                    pa.doi_url,
                    pa.publication_url,
                    pa.pdf_indexed
                FROM public.hcp_publication p
                JOIN public.hcp h
                    ON h.hcp_id = p.hcp_id
                   AND h.tenant_id = p.tenant_id
                LEFT JOIN public.pubmed_articles pa
                    ON pa.pmid = p.publication_id_external
                WHERE p.tenant_id = :tenant_id
                  AND h.source_hcp_id = :source_hcp_id
                ORDER BY
                    COALESCE(NULLIF(p.publication_id_external, ''), p.hcp_publication_id::TEXT),
                    p.publication_date DESC NULLS LAST,
                    p.hcp_publication_id
                """
            ),
            {"tenant_id": tenant_uuid, "source_hcp_id": source_hcp_id},
        )
        rows = [dict(r._mapping) for r in result]
        # Sort by publication_date descending after dedup.
        # Use date.max as sentinel so NULL dates sort first, matching
        # PostgreSQL's default DESC NULLS FIRST behaviour.
        rows.sort(
            key=lambda r: r.get("publication_date") or date.max,
            reverse=True,
        )
        return rows

    def get_hcp_focus_areas_by_source_ids(
        self,
        source_hcp_ids: list[str] | None,
        tenant_id: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        source_hcp_ids = _normalize_source_hcp_ids(source_hcp_ids)
        if not source_hcp_ids or not tenant_id:
            return []

        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return []

        from sqlalchemy import text

        safe_limit = max(1, min(int(limit or 100), 500))
        session = self._session
        result = session.execute(
            text(
                """
                SELECT
                    fa.hcp_focus_area_id,
                    fa.tenant_id,
                    fa.hcp_id,
                    fa.source_hcp_id,
                    fa.npi_number,
                    fa.se_id,
                    fa.focus_name,
                    fa.source_system,
                    h.full_name AS hcp_name,
                    h.primary_specialty,
                    h.city AS hcp_city,
                    h.state AS hcp_state
                FROM public.hcp_focus_area fa
                JOIN public.hcp h
                  ON h.hcp_id = fa.hcp_id
                 AND h.tenant_id = fa.tenant_id
                JOIN public.personas p
                  ON p.tenant_id = h.tenant_id
                 AND p.id = h.persona_id
                WHERE fa.tenant_id = :tenant_id
                  AND h.source_hcp_id = ANY(:source_hcp_ids)
                  AND LOWER(p.persona_code) = 'msl'
                ORDER BY h.full_name NULLS LAST, fa.focus_name
                LIMIT :limit
                """
            ),
            {
                "tenant_id": tenant_uuid,
                "source_hcp_ids": source_hcp_ids,
                "limit": safe_limit,
            },
        )
        return [dict(r._mapping) for r in result]

    def match_medical_event_names(
        self,
        event_names: list[str] | None,
        tenant_id: str,
        limit: int = 3,
        threshold: float = 0.25,
    ) -> list[dict[str, Any]]:
        if not event_names or not tenant_id:
            return []

        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return []

        from sqlalchemy import text

        safe_limit = max(1, min(int(limit or 3), 10))
        safe_threshold = max(0.0, min(float(threshold), 1.0))
        session = self._session
        matches: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for event_name in event_names:
            query = str(event_name or "").strip()
            if not query:
                continue
            like_pattern = f"%{_escape_like_term(query.lower())}%"
            result = session.execute(
                text(
                    """
                    WITH candidate_events AS (
                        SELECT DISTINCT me.event_name
                        FROM public.hcp_medical_event me
                        JOIN public.hcp h
                          ON h.hcp_id = me.hcp_id
                         AND h.tenant_id = me.tenant_id
                        JOIN public.personas p
                          ON p.tenant_id = h.tenant_id
                         AND p.id = h.persona_id
                        WHERE me.tenant_id = :tenant_id
                          AND me.event_name IS NOT NULL
                          AND LOWER(p.persona_code) = 'msl'
                    )
                    SELECT
                        event_name,
                        CASE
                            WHEN LOWER(event_name) = LOWER(:query) THEN 1.0
                            WHEN LOWER(event_name) LIKE :like_pattern ESCAPE '\\' THEN 0.95
                            ELSE similarity(LOWER(event_name), LOWER(:query))
                        END AS match_score
                    FROM candidate_events
                    WHERE LOWER(event_name) LIKE :like_pattern ESCAPE '\\'
                       OR similarity(LOWER(event_name), LOWER(:query)) >= :threshold
                    ORDER BY match_score DESC, event_name
                    LIMIT :limit
                    """
                ),
                {
                    "tenant_id": tenant_uuid,
                    "query": query,
                    "like_pattern": like_pattern,
                    "threshold": safe_threshold,
                    "limit": safe_limit,
                },
            )
            for row in result:
                key = (query, row.event_name)
                if key in seen:
                    continue
                seen.add(key)
                matches.append(
                    {
                        "query": query,
                        "event_name": row.event_name,
                        "match_score": float(row.match_score or 0),
                    }
                )
        return matches

    def get_hcp_medical_events(
        self,
        source_hcp_ids: list[str] | None = None,
        event_names: list[str] | None = None,
        tenant_id: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        source_hcp_ids = _normalize_source_hcp_ids(source_hcp_ids)
        event_names = [
            str(event_name or "").strip()
            for event_name in event_names or []
            if str(event_name or "").strip()
        ]
        if not tenant_id or (not source_hcp_ids and not event_names):
            return []

        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return []

        from sqlalchemy import text

        safe_limit = max(1, min(int(limit or 100), 500))
        filters = [
            "me.tenant_id = :tenant_id",
            "LOWER(p.persona_code) = 'msl'",
        ]
        params: dict[str, Any] = {"tenant_id": tenant_uuid, "limit": safe_limit}
        if source_hcp_ids:
            filters.append("h.source_hcp_id = ANY(:source_hcp_ids)")
            params["source_hcp_ids"] = source_hcp_ids
        if event_names:
            filters.append("me.event_name = ANY(:event_names)")
            params["event_names"] = event_names

        sql = f"""
            SELECT
                me.hcp_medical_event_id,
                me.tenant_id,
                me.hcp_id,
                me.source_hcp_id,
                me.npi_number,
                me.se_id,
                me.position,
                me.talk_title,
                me.talk_title_translation,
                me.source_event_id,
                me.event_name,
                me.event_start_date,
                me.event_end_date,
                me.event_type,
                me.event_country,
                me.event_city,
                me.source_system,
                h.full_name AS hcp_name,
                h.primary_specialty,
                h.city AS hcp_city,
                h.state AS hcp_state
            FROM public.hcp_medical_event me
            JOIN public.hcp h
              ON h.hcp_id = me.hcp_id
             AND h.tenant_id = me.tenant_id
            JOIN public.personas p
              ON p.tenant_id = h.tenant_id
             AND p.id = h.persona_id
            WHERE {" AND ".join(filters)}
            ORDER BY
                me.event_start_date DESC NULLS LAST,
                me.event_name,
                h.full_name NULLS LAST,
                me.position NULLS LAST
            LIMIT :limit
        """

        session = self._session
        result = session.execute(text(sql), params)
        return [dict(r._mapping) for r in result]

    def get_hcp_affiliation(self, hcp_id: str) -> list[dict[str, Any]]:
        if not hcp_id:
            return []

        session = self._session
        stmt = select(HCPAffiliation).where(HCPAffiliation.hcp_id == uuid.UUID(hcp_id))
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]

    def get_hcp_specializations(self, hcp_id: str) -> list[dict[str, Any]]:
        if not hcp_id:
            return []

        session = self._session
        stmt = (
            select(Specialization, HCPSpecializationMap.is_primary)
            .join(
                HCPSpecializationMap,
                HCPSpecializationMap.specialization_id
                == Specialization.specialization_id,
            )
            .where(HCPSpecializationMap.hcp_id == uuid.UUID(hcp_id))
        )
        result = session.execute(stmt)
        return [
            {**_to_dict(spec), "is_primary": is_primary}
            for spec, is_primary in result.all()
        ]

    def match_hcp_names(self, names: list[str], tenant_id: str) -> list[str]:
        if not names or not tenant_id:
            return []

        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return []

        session = self._session
        matched: list[str] = []
        seen: set[str] = set()
        for name in names:
            search_name = (name or "").strip()
            if not search_name:
                continue
            search_pattern = f"%{_escape_like_term(search_name)}%"
            stmt = (
                select(HCP.source_hcp_id)
                .where(
                    HCP.tenant_id == tenant_uuid,
                    HCP.full_name.ilike(search_pattern, escape="\\"),
                )
                .limit(3)
            )
            rows = session.execute(stmt).scalars().all()
            for sid in rows:
                if sid and sid not in seen:
                    seen.add(sid)
                    matched.append(sid)
        return matched

    def get_all_hcp_names(self, tenant_id: str) -> list[dict[str, Any]]:
        if not tenant_id:
            return []

        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return []

        session = self._session
        stmt = select(HCP.source_hcp_id, HCP.full_name).where(
            HCP.tenant_id == tenant_uuid
        )
        result = session.execute(stmt)
        return [
            {"source_hcp_id": row.source_hcp_id, "full_name": row.full_name}
            for row in result.all()
        ]
