"""
Narrow purpose-built DB queries for the CSV→Postgres migration.

Each function returns the minimal shape its caller actually needs (an int, a
short list of dicts, a single dict, or a small DataFrame) rather than
materializing a CSV-shaped DataFrame only to aggregate/filter it in pandas.

Phase 1 policy (feature flagging):

- This module is purely additive. Importing it has no runtime side effects.
- Functions here are DB-backed helpers used by structured-data callers.
- All functions swallow unexpected DB errors, log them, and return a safe
  default (0 / empty list / None / empty DataFrame) so a mis-configured DB
  never takes down the LLM prompt pipeline or a REST endpoint.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Iterable, Literal, Optional

import pandas as pd

from libs.database.tenant_repository import get_tenant_id_by_name
from libs.structured_data.provider import (
    HCP_DATAFRAME_COLUMNS,
    INTERACTIONS_DATAFRAME_COLUMNS,
    NBA_DATAFRAME_COLUMNS,
    PUBLICATIONS_DATAFRAME_COLUMNS,
    SALES_DATAFRAME_COLUMNS,
    SITE_DATAFRAME_COLUMNS,
    TAM_DATAFRAME_COLUMNS,
    _has_tenant_wide_structured_access,
    _resolve_persona_ecosystems,
    _resolve_tam_ecosystems,
    _structured_row_persona,
    get_hcp_dataframe,  # noqa: F401 - resolved dynamically via _DATASET_GETTER_NAMES
    get_interactions_dataframe,  # noqa: F401 - resolved dynamically via _DATASET_GETTER_NAMES
    get_nba_dataframe,  # noqa: F401 - resolved dynamically via _DATASET_GETTER_NAMES
    get_publications_dataframe,  # noqa: F401 - resolved dynamically via _DATASET_GETTER_NAMES
    get_sales_dataframe,  # noqa: F401 - resolved dynamically via _DATASET_GETTER_NAMES
    get_site_dataframe,  # noqa: F401 - resolved dynamically via _DATASET_GETTER_NAMES
    get_tam_dataframe,  # noqa: F401 - resolved dynamically via _DATASET_GETTER_NAMES
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _open_session():
    """Return a new sync DB session. Imported lazily so tests can patch it."""
    from libs.database.sync_session import SyncSessionLocal

    return SyncSessionLocal()


def _scalar_or_default(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    return value


def _rows_as_dicts(result) -> list[dict]:
    return [dict(row._mapping) for row in result]


def _normalize_persona_code(persona: Optional[str]) -> str:
    normalized = (persona or "tam").strip().lower()
    return normalized or "tam"


def _resolve_tenant_name(tenant_id: Optional[str]) -> str:
    return tenant_id or os.getenv("TENANT_NAME", "")


def _resolve_scope(
    session, user_id: str, tenant_id: Optional[str], persona: Optional[str] = None
) -> tuple[Optional[Any], list[str], list[str]]:
    """
    Resolve tenant UUID and persona-scoped ecosystem codes/names for a user.
    Returns (tenant_uuid, eco_codes, eco_names). Any of them may be empty.

    The pre-resolved `tenant_uuid` is threaded into `_resolve_tam_ecosystems`
    so the tenant is looked up only once per `_resolve_scope` call instead of
    twice (each lookup would otherwise open its own DB session).
    """
    tenant_name = _resolve_tenant_name(tenant_id)
    tenant_uuid = get_tenant_id_by_name(tenant_name)
    if not tenant_uuid:
        return None, [], []
    if persona is None or persona.strip().lower() == "tam":
        codes, names = _resolve_tam_ecosystems(
            user_id, tenant_name, session, tenant_uuid=tenant_uuid
        )
    else:
        codes, names = _resolve_persona_ecosystems(
            user_id, tenant_name, session, tenant_uuid=tenant_uuid, persona=persona
        )
    return tenant_uuid, codes, names


@dataclass(frozen=True)
class _PersonaQueryScope:
    tenant_uuid: Any
    persona_code: str
    row_persona: str
    tenant_wide_access: bool
    eco_names: list[str]
    require_user_hcp_alignment: bool = False


def _get_persona_query_scope(
    session,
    user_id: str,
    tenant_id: Optional[str],
    persona: Optional[str],
    *,
    require_ecosystems: bool = True,
) -> Optional[_PersonaQueryScope]:
    """Resolve tenant, row persona, and optional ecosystem scope once per query."""
    persona_code = _normalize_persona_code(persona)
    tenant_wide_access = _has_tenant_wide_structured_access(persona_code)
    row_persona = _structured_row_persona(persona_code)
    if tenant_wide_access:
        tenant_uuid = get_tenant_id_by_name(_resolve_tenant_name(tenant_id))
        eco_names: list[str] = []
    else:
        tenant_uuid, _, eco_names = _resolve_scope(
            session, user_id, tenant_id, persona_code
        )
    if not tenant_uuid or (
        require_ecosystems and not tenant_wide_access and not eco_names
    ):
        return None
    return _PersonaQueryScope(
        tenant_uuid=tenant_uuid,
        persona_code=persona_code,
        row_persona=row_persona,
        tenant_wide_access=tenant_wide_access,
        eco_names=eco_names,
    )


def _get_proactive_query_scope(
    session,
    user_id: str,
    tenant_id: Optional[str],
    persona: Optional[str],
    *,
    require_ecosystems: bool = True,
) -> Optional[_PersonaQueryScope]:
    """Scope used for default/top-list recommendations, not named lookups."""
    persona_code = _normalize_persona_code(persona)
    row_persona = _structured_row_persona(persona_code)

    if persona_code == "msl":
        tenant_uuid, _, eco_names = _resolve_scope(
            session, user_id, tenant_id, persona_code
        )
        tenant_wide_access = False
    else:
        tenant_uuid = get_tenant_id_by_name(_resolve_tenant_name(tenant_id))
        eco_names = []
        tenant_wide_access = True

    if not tenant_uuid or (
        persona_code == "msl"
        and require_ecosystems
        and not tenant_wide_access
        and not eco_names
    ):
        return None

    return _PersonaQueryScope(
        tenant_uuid=tenant_uuid,
        persona_code=persona_code,
        row_persona=row_persona,
        tenant_wide_access=tenant_wide_access,
        eco_names=eco_names,
        require_user_hcp_alignment=persona_code == "tam",
    )


def _get_ecosystem_query_scope(
    session,
    user_id: str,
    tenant_id: Optional[str],
    persona: Optional[str],
    *,
    require_ecosystems: bool = True,
) -> Optional[_PersonaQueryScope]:
    """Directory scope for a selected user's ecosystem(s), without HCP alignment narrowing."""
    persona_code = _normalize_persona_code(persona)
    row_persona = _structured_row_persona(persona_code)
    tenant_uuid, _, eco_names = _resolve_scope(
        session, user_id, tenant_id, persona_code
    )
    if not tenant_uuid or (require_ecosystems and not eco_names):
        return None
    return _PersonaQueryScope(
        tenant_uuid=tenant_uuid,
        persona_code=persona_code,
        row_persona=row_persona,
        tenant_wide_access=False,
        eco_names=eco_names,
        require_user_hcp_alignment=False,
    )


def _normalize_territory_scope(territory_scope: Optional[str]) -> str:
    normalized = (territory_scope or "region").strip().lower()
    return (
        normalized
        if normalized in {"region", "expanded", "alignment", "ecosystem", "all"}
        else "region"
    )


def _get_directory_query_scope(
    session,
    user_id: str,
    tenant_id: Optional[str],
    persona: Optional[str],
    territory_scope: Optional[str] = "region",
) -> Optional[_PersonaQueryScope]:
    """HCP directory scope: region (proactive) vs expanded (tenant-wide persona rows)."""
    scope = _normalize_territory_scope(territory_scope)
    if scope in {"expanded", "all"}:
        return _get_persona_query_scope(session, user_id, tenant_id, persona)
    if scope == "ecosystem":
        return _get_ecosystem_query_scope(session, user_id, tenant_id, persona)
    if scope == "alignment":
        return _get_proactive_query_scope(session, user_id, tenant_id, persona)
    return _get_proactive_query_scope(session, user_id, tenant_id, persona)


def _apply_hcp_detail_scope_sql(sql_text: str, scope: _PersonaQueryScope) -> str:
    if scope.tenant_wide_access:
        sql_text = sql_text.replace(
            "  AND h.ecosystem_name = ANY(:eco_names)\n",
            "",
        )
    if scope.require_user_hcp_alignment:
        sql_text = sql_text.replace(
            "  AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :persona\n",
            "  AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :persona\n"
            f"  AND {_HCP_USER_ALIGNMENT_FILTER.strip()}\n",
        )
    return sql_text


def _apply_site_detail_scope_sql(sql_text: str, scope: _PersonaQueryScope) -> str:
    if scope.tenant_wide_access:
        sql_text = sql_text.replace(
            "  AND s.ecosystem_name = ANY(:eco_names)\n",
            "",
        )
    if scope.require_user_hcp_alignment:
        sql_text = sql_text.replace(
            "  AND COALESCE(LOWER(site_persona.persona_code), 'tam') = :persona\n",
            "  AND COALESCE(LOWER(site_persona.persona_code), 'tam') = :persona\n"
            f"  AND {_SITE_USER_ALIGNMENT_FILTER.strip()}\n",
        )
    return sql_text


def _get_sales_query_scope(
    session,
    user_id: str,
    tenant_id: Optional[str],
    persona: Optional[str],
) -> Optional[_PersonaQueryScope]:
    """Sales data remains commercial-only, even with expanded MSL row access."""
    if _normalize_persona_code(persona) == "msl":
        return None
    return _get_persona_query_scope(session, user_id, tenant_id, persona)


def _scope_params(scope: _PersonaQueryScope, **extra: Any) -> dict[str, Any]:
    return {
        "tenant_id": scope.tenant_uuid,
        "eco_names": scope.eco_names,
        "scope_persona": scope.persona_code,
        "row_persona": scope.row_persona,
        "persona": scope.row_persona,
        "tenant_wide_access": scope.tenant_wide_access,
        "require_user_hcp_alignment": scope.require_user_hcp_alignment,
        **extra,
    }


_HCP_ROW_PERSONA_FILTER = """
COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :row_persona
"""


_SITE_ROW_PERSONA_FILTER = """
COALESCE(LOWER(site_persona.persona_code), 'tam') = :row_persona
"""


_INTERACTION_ROW_PERSONA_FILTER = """
COALESCE(
    LOWER(hcp_persona.persona_code),
    LOWER(site_persona.persona_code),
    CASE WHEN i.source_system = 'medical' THEN 'msl' END,
    'tam'
) = :row_persona
"""


_INTERACTION_VISIBLE_PERSONAS_FILTER = """
COALESCE(
    LOWER(hcp_persona.persona_code),
    LOWER(site_persona.persona_code),
    CASE WHEN i.source_system = 'medical' THEN 'msl' END,
    'tam'
) = ANY(:visible_interaction_personas)
"""


def visible_interaction_personas(viewer_persona: Optional[str]) -> list[str]:
    """Asymmetric card visibility: MSL can see commercial + medical, TAM commercial only."""
    return (
        ["tam", "msl"] if _normalize_persona_code(viewer_persona) == "msl" else ["tam"]
    )


_HCP_USER_ALIGNMENT_FILTER = """
(
    NOT :require_user_hcp_alignment
    OR EXISTS (
        SELECT 1
        FROM public.field_hcp_alignment aligned_hcp
        LEFT JOIN public.users alignment_user
            ON alignment_user.id = aligned_hcp.user_id
        WHERE aligned_hcp.tenant_id = :tenant_id
          AND aligned_hcp.hcp_id = h.hcp_id
          AND COALESCE(aligned_hcp.is_current, TRUE)
          AND COALESCE(alignment_user.provider_user_id, aligned_hcp.territory_id) = :user_id
    )
)
"""


_SITE_USER_ALIGNMENT_FILTER = """
(
    NOT :require_user_hcp_alignment
    OR EXISTS (
        SELECT 1
        FROM public.hcp_affiliation aligned_affiliation
        JOIN public.field_hcp_alignment aligned_hcp
            ON aligned_hcp.hcp_id = aligned_affiliation.hcp_id
           AND aligned_hcp.tenant_id = :tenant_id
           AND COALESCE(aligned_hcp.is_current, TRUE)
        LEFT JOIN public.users alignment_user
            ON alignment_user.id = aligned_hcp.user_id
        WHERE aligned_affiliation.site_id = s.site_id
          AND aligned_affiliation.tenant_id = :tenant_id
          AND COALESCE(alignment_user.provider_user_id, aligned_hcp.territory_id) = :user_id
    )
)
"""


_INTERACTION_USER_ALIGNMENT_FILTER = """
(
    NOT :require_user_hcp_alignment
    OR EXISTS (
        SELECT 1
        FROM public.field_hcp_alignment aligned_hcp
        LEFT JOIN public.users alignment_user
            ON alignment_user.id = aligned_hcp.user_id
        WHERE aligned_hcp.tenant_id = :tenant_id
          AND aligned_hcp.hcp_id = h.hcp_id
          AND COALESCE(aligned_hcp.is_current, TRUE)
          AND COALESCE(alignment_user.provider_user_id, aligned_hcp.territory_id) = :user_id
    )
    OR (
        h.hcp_id IS NULL
        AND EXISTS (
            SELECT 1
            FROM public.hcp_affiliation aligned_affiliation
            JOIN public.field_hcp_alignment aligned_hcp
                ON aligned_hcp.hcp_id = aligned_affiliation.hcp_id
               AND aligned_hcp.tenant_id = :tenant_id
               AND COALESCE(aligned_hcp.is_current, TRUE)
            LEFT JOIN public.users alignment_user
                ON alignment_user.id = aligned_hcp.user_id
            WHERE aligned_affiliation.site_id = s.site_id
              AND aligned_affiliation.tenant_id = :tenant_id
              AND COALESCE(alignment_user.provider_user_id, aligned_hcp.territory_id) = :user_id
        )
    )
)
"""


def _normalize_brand(brand: str) -> str:
    return (brand or "").strip().upper()


def _normalize_brands(brands: Iterable[str]) -> list[str]:
    return sorted({_normalize_brand(b) for b in brands if b})


def _escape_like_pattern(value: str) -> str:
    """Escape SQL LIKE wildcards so user search input is treated literally.

    Escapes `\\`, `%`, and `_` so a user search for e.g. `100%` matches the
    literal substring `100%` instead of `100` followed by anything. Intended
    to be used with a `LIKE :param ESCAPE '\\'` clause.
    """
    return (value or "").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


_SITE_STATIC_METRIC_PIVOT_CTE = """
site_static_metric_pivot AS (
    SELECT
        sm.site_id,
        MAX(CASE WHEN sm.metric_name = 'genentech_discount_program_eligible_flag' THEN sm.metric_text_value END) AS genentech_discount_program_eligible_flag,
        MAX(CASE WHEN sm.metric_name = 'actemra_target_flag' THEN sm.metric_text_value END) AS actemra_target_flag,
        MAX(CASE WHEN sm.metric_name = 'actemra_iv_sc_sales_2h25' THEN sm.metric_numeric_value END) AS actemra_iv_sc_sales_2h25,
        MAX(CASE WHEN sm.metric_name = 'actemra_iv_sales_2h25' THEN sm.metric_numeric_value END) AS actemra_iv_sales_2h25,
        MAX(CASE WHEN sm.metric_name = 'actemra_sc_sales_2h25' THEN sm.metric_numeric_value END) AS actemra_sc_sales_2h25,
        MAX(CASE WHEN sm.metric_name = 'actemra_iv_ms_q4_25' THEN sm.metric_numeric_value END) AS actemra_iv_ms_q4_25,
        MAX(CASE WHEN sm.metric_name = 'actemra_sc_ms_q4_25' THEN sm.metric_numeric_value END) AS actemra_sc_ms_q4_25
    FROM public.site_metrics sm
    WHERE sm.metric_name IS NOT NULL
      AND sm.tenant_id = :tenant_id
    GROUP BY sm.site_id
)
"""


# ---------------------------------------------------------------------------
# Static-context helpers: HCP territory
# ---------------------------------------------------------------------------


def count_hcps_in_territory(
    user_id: str,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> int:
    """`SELECT COUNT(*)` of HCPs scoped to the user's persona ecosystem(s)."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope_getter = (
            _get_proactive_query_scope if proactive_scope else _get_persona_query_scope
        )
        scope = scope_getter(session, user_id, tenant_id, persona)
        if scope is None:
            return 0
        result = session.execute(
            text(
                f"""
                SELECT COUNT(*) AS total
                FROM public.hcp h
                LEFT JOIN public.personas hcp_persona
                    ON hcp_persona.id = h.persona_id
                   AND hcp_persona.tenant_id = h.tenant_id
                WHERE h.tenant_id = :tenant_id
                  AND (:tenant_wide_access OR h.ecosystem_name = ANY(:eco_names))
                  AND {_HCP_ROW_PERSONA_FILTER}
                  AND {_HCP_USER_ALIGNMENT_FILTER}
                """
            ),
            _scope_params(scope, user_id=user_id),
        )
        return int(result.scalar() or 0)
    except Exception as exc:
        logger.error("count_hcps_in_territory failed user_id=%s err=%s", user_id, exc)
        return 0
    finally:
        session.close()


def count_sites_in_territory(
    user_id: str,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> int:
    """`SELECT COUNT(*)` of non-corporate sites scoped to the user's persona."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope_getter = (
            _get_proactive_query_scope if proactive_scope else _get_persona_query_scope
        )
        scope = scope_getter(session, user_id, tenant_id, persona)
        if scope is None:
            return 0
        result = session.execute(
            text(
                f"""
                SELECT COUNT(*) AS total
                FROM public.site s
                LEFT JOIN public.personas site_persona
                    ON site_persona.id = s.persona_id
                   AND site_persona.tenant_id = s.tenant_id
                WHERE s.tenant_id = :tenant_id
                  AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
                  AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
                  AND {_SITE_ROW_PERSONA_FILTER}
                  AND {_SITE_USER_ALIGNMENT_FILTER}
                """
            ),
            _scope_params(scope, user_id=user_id),
        )
        return int(result.scalar() or 0)
    except Exception as exc:
        logger.error("count_sites_in_territory failed user_id=%s err=%s", user_id, exc)
        return 0
    finally:
        session.close()


def count_aligned_hcps(
    user_id: str,
    tenant_id: Optional[str] = None,
) -> int:
    """Count HCPs whose current alignment resolves to this TAM's provider user id."""
    from sqlalchemy import text

    session = _open_session()
    try:
        tenant_uuid = get_tenant_id_by_name(_resolve_tenant_name(tenant_id))
        if not tenant_uuid:
            return 0
        result = session.execute(
            text(
                """
                SELECT COUNT(*) AS total
                FROM public.field_hcp_alignment
                LEFT JOIN public.users alignment_user
                    ON alignment_user.id = field_hcp_alignment.user_id
                WHERE field_hcp_alignment.tenant_id = :tenant_id
                  AND COALESCE(field_hcp_alignment.is_current, TRUE)
                  AND COALESCE(alignment_user.provider_user_id, field_hcp_alignment.territory_id) = :user_id
                """
            ),
            {"tenant_id": tenant_uuid, "user_id": user_id},
        )
        return int(result.scalar() or 0)
    except Exception as exc:
        logger.error("count_aligned_hcps failed user_id=%s err=%s", user_id, exc)
        return 0
    finally:
        session.close()


def list_territory_ecosystems(
    user_id: str,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
) -> list[dict]:
    """Return `[{ecosystem_code, ecosystem_name}, ...]` for the user's persona."""
    from sqlalchemy import text

    session = _open_session()
    try:
        tenant_uuid = get_tenant_id_by_name(_resolve_tenant_name(tenant_id))
        if not tenant_uuid:
            return []
        persona_code = _normalize_persona_code(persona)
        result = session.execute(
            text(
                """
                SELECT DISTINCT
                    eco.ecosystem_code,
                    eco.ecosystem_name,
                    pm.product AS product_brand_name,
                    pm.ta AS therapeutic_area_description
                FROM public.users u
                JOIN public.persona_mapping pm
                    ON pm.tenant_id = u.tenant_id
                   AND pm.user_id = u.id
                JOIN public.personas p
                    ON p.id = pm.persona_id
                LEFT JOIN LATERAL unnest(
                    COALESCE(pm.ecosystem_code, ARRAY[]::VARCHAR[]),
                    COALESCE(pm.ecosystem_name, ARRAY[]::VARCHAR[])
                ) AS eco(ecosystem_code, ecosystem_name) ON TRUE
                WHERE u.tenant_id = :tenant_id
                  AND u.provider_user_id = :user_id
                  AND LOWER(p.persona_code) = :persona
                  AND (eco.ecosystem_code IS NOT NULL OR eco.ecosystem_name IS NOT NULL)
                ORDER BY eco.ecosystem_code NULLS LAST, eco.ecosystem_name NULLS LAST
                """
            ),
            {"tenant_id": tenant_uuid, "user_id": user_id, "persona": persona_code},
        )
        return [
            {
                "ecosystem_code": row._mapping.get("ecosystem_code") or "",
                "ecosystem_name": row._mapping.get("ecosystem_name") or "",
                "product_brand_name": row._mapping.get("product_brand_name") or "",
                "therapeutic_area_description": row._mapping.get(
                    "therapeutic_area_description"
                )
                or "",
            }
            for row in result
        ]
    except Exception as exc:
        logger.error("list_territory_ecosystems failed user_id=%s err=%s", user_id, exc)
        return []
    finally:
        session.close()


_TOP_HCP_SQL = f"""
WITH ranked_hcps AS (
    SELECT
        h.hcp_id,
        MAX(hm.metric_value) AS total_diagnosed_ln_patient_count
    FROM public.hcp_metrics hm
    JOIN public.hcp h
        ON h.hcp_id = hm.hcp_id
       AND h.tenant_id = hm.tenant_id
    LEFT JOIN public.personas hcp_persona
        ON hcp_persona.id = h.persona_id
       AND hcp_persona.tenant_id = h.tenant_id
    WHERE hm.tenant_id = :tenant_id
      AND hm.metric_name = 'TOTAL DIAGNOSED LN PATIENTS'
      AND hm.hcp_id IS NOT NULL
      AND (:tenant_wide_access OR h.ecosystem_name = ANY(:eco_names))
      AND {_HCP_ROW_PERSONA_FILTER}
      AND {_HCP_USER_ALIGNMENT_FILTER}
    GROUP BY h.hcp_id
    HAVING MAX(hm.metric_value) > 0
    ORDER BY MAX(hm.metric_value) DESC NULLS LAST
    LIMIT :limit
),
hcp_metric_pivot AS (
    SELECT
        hm.hcp_id,
        MAX(CASE WHEN hm.metric_name = 'TOTAL DIAGNOSED LN PATIENTS' THEN hm.metric_value END) AS total_diagnosed_ln_patient_count,
        MAX(CASE WHEN hm.metric_name = 'ADVANCED THERAPY LN PATIENTS' THEN hm.metric_value END) AS advanced_therapy_for_ln_patients_count,
        MAX(CASE WHEN hm.metric_name = 'STANDARD THERAPY LN PATIENTS' THEN hm.metric_value END) AS standard_therapy_for_ln_patients_count,
        MAX(CASE WHEN hm.metric_name = 'BENLYSTA SC' THEN hm.metric_value END) AS benlysta_sc,
        MAX(CASE WHEN hm.metric_name = 'BENLYSTA IV' THEN hm.metric_value END) AS benlysta_iv,
        MAX(CASE WHEN hm.metric_name = 'RTX OR BIOSIMILARS' THEN hm.metric_value END) AS rtx_or_biosimilars,
        MAX(CASE WHEN hm.metric_name = 'SAPHNELO' THEN hm.metric_value END) AS saphnelo
    FROM public.hcp_metrics hm
    JOIN ranked_hcps ranked
        ON ranked.hcp_id = hm.hcp_id
    WHERE hm.tenant_id = :tenant_id
    GROUP BY hm.hcp_id
)
SELECT
    h.source_hcp_id AS hcp_mdm_id,
    h.full_name AS hcp_name,
    COALESCE(alignment.priority_tier, s.account_priority) AS account_priority,
    h.primary_specialty AS primary_phyn_spcl_desc,
    s.site_name,
    s.city AS site_city,
    m.total_diagnosed_ln_patient_count,
    m.advanced_therapy_for_ln_patients_count,
    m.standard_therapy_for_ln_patients_count,
    m.benlysta_sc,
    m.benlysta_iv,
    m.rtx_or_biosimilars,
    m.saphnelo,
    latest.crm_user_name,
    TO_CHAR(latest.interaction_ts AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS') AS crm_call_datetime,
    latest.crm_call_topic,
    latest.crm_product_name,
    latest.crm_call_notes,
    latest.aggregated_notes,
    latest.crm_insight_text
FROM ranked_hcps ranked
JOIN public.hcp h
    ON h.hcp_id = ranked.hcp_id
LEFT JOIN LATERAL (
    SELECT
        a.priority_tier,
        COALESCE(alignment_user.provider_user_id, a.territory_id) AS aligned_user_id
    FROM public.field_hcp_alignment a
    LEFT JOIN public.users alignment_user
        ON alignment_user.id = a.user_id
    WHERE a.tenant_id = :tenant_id
      AND a.hcp_id = h.hcp_id
      AND COALESCE(a.is_current, TRUE)
    ORDER BY
        (COALESCE(alignment_user.provider_user_id, a.territory_id) = :user_id) DESC,
        a.priority_tier NULLS LAST
    LIMIT 1
) alignment ON TRUE
LEFT JOIN LATERAL (
    SELECT primary_affiliation.site_id
    FROM public.hcp_affiliation primary_affiliation
    WHERE primary_affiliation.tenant_id = :tenant_id
      AND primary_affiliation.hcp_id = h.hcp_id
      AND primary_affiliation.is_primary IS TRUE
    ORDER BY primary_affiliation.site_id
    LIMIT 1
) af ON TRUE
LEFT JOIN public.site s
    ON s.site_id = af.site_id
LEFT JOIN hcp_metric_pivot m
    ON m.hcp_id = h.hcp_id
LEFT JOIN LATERAL (
    SELECT
        i.interaction_ts,
        COALESCE(
            i.source_persona_name,
            NULLIF(TRIM(CONCAT_WS(' ', interaction_user.first_name, interaction_user.last_name)), ''),
            interaction_user.provider_user_id
        ) AS crm_user_name,
        i.topic AS crm_call_topic,
        COALESCE(i.source_product_name, pr.brand_name) AS crm_product_name,
        i.notes AS crm_call_notes,
        i.aggregated_notes,
        i.insight_text AS crm_insight_text
    FROM public.hcp_interactions i
    LEFT JOIN public.users interaction_user ON interaction_user.id = i.user_id
    LEFT JOIN public.product pr ON pr.product_id = i.product_id
    WHERE i.hcp_id = h.hcp_id
      AND i.tenant_id = :tenant_id
    ORDER BY i.interaction_ts DESC NULLS LAST
    LIMIT 1
) latest ON TRUE
ORDER BY ranked.total_diagnosed_ln_patient_count DESC NULLS LAST
LIMIT :limit
"""


def get_top_hcps_by_ln_volume(
    user_id: str,
    limit: int = 10,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> list[dict]:
    """Top persona-scoped HCPs by `TOTAL DIAGNOSED LN PATIENTS` with latest interaction."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope_getter = (
            _get_proactive_query_scope if proactive_scope else _get_persona_query_scope
        )
        scope = scope_getter(
            session,
            user_id,
            tenant_id,
            persona,
            require_ecosystems=(
                _normalize_persona_code(persona) == "msl"
                if proactive_scope
                else _normalize_persona_code(persona) != "tam"
            ),
        )
        if scope is None:
            return []
        result = session.execute(
            text(_TOP_HCP_SQL),
            _scope_params(scope, user_id=user_id, limit=int(limit)),
        )
        return _rows_as_dicts(result)
    except Exception as exc:
        logger.error("get_top_hcps_by_ln_volume failed user_id=%s err=%s", user_id, exc)
        return []
    finally:
        session.close()


_SITE_METRIC_METRIC_NAMES = {
    "ln_patients": ["NUMBER OF UNIQUE PATIENTS DIAGNOSED"],
    "saphnelo": ["SAPHNELO"],
    "benlysta_total": ["BENLYSTA SC", "BENLYSTA IV"],
}


_TOP_SITES_BY_METRIC_SQL = f"""
WITH site_metric_pivot AS (
    SELECT
        site_id,
        MAX(CASE WHEN metric_name = 'NUMBER OF UNIQUE PATIENTS DIAGNOSED' THEN metric_value END) AS number_of_unique_patients_diagnosed,
        MAX(CASE WHEN metric_name = 'NUMBER OF UNIQUE STANDARD THERAPY PATIENTS' THEN metric_value END) AS number_of_unique_standard_therapy_patients,
        MAX(CASE WHEN metric_name = 'NUMBER OF UNIQUE ADVANCED THERAPY PATIENTS' THEN metric_value END) AS number_of_unique_advanced_therapy_patients,
        MAX(CASE WHEN metric_name = 'NUMBER OF ALL RHEUMS' THEN metric_value END) AS number_of_all_rheums,
        MAX(CASE WHEN metric_name = 'NUMBER OF ALL NEPHS' THEN metric_value END) AS number_of_all_nephs,
        MAX(CASE WHEN metric_name = 'TOTAL NUMBER OF HCP' THEN metric_value END) AS total_number_of_hcp,
        MAX(CASE WHEN metric_name = 'BENLYSTA SC' THEN metric_value END) AS benlysta_sc,
        MAX(CASE WHEN metric_name = 'BENLYSTA IV' THEN metric_value END) AS benlysta_iv,
        MAX(CASE WHEN metric_name = 'RTX OR BIOSIMILARS' THEN metric_value END) AS rtx_or_biosimilars,
        MAX(CASE WHEN metric_name = 'SAPHNELO' THEN metric_value END) AS saphnelo
    FROM public.hcp_metrics
    WHERE tenant_id = :tenant_id
      AND site_id IS NOT NULL
    GROUP BY site_id
)
SELECT
    s.source_site_id AS site_mdm_id,
    s.site_name,
    s.address_line_1 AS site_address_1,
    s.city AS site_city,
    s.state AS site_state,
    s.postal_code AS site_zip,
    s.site_type,
    s.site_sub_type,
    s.account_priority,
    m.number_of_unique_patients_diagnosed,
    m.number_of_unique_standard_therapy_patients,
    m.number_of_unique_advanced_therapy_patients,
    m.total_number_of_hcp,
    m.number_of_all_rheums,
    m.number_of_all_nephs,
    m.benlysta_sc,
    m.benlysta_iv,
    m.rtx_or_biosimilars,
    m.saphnelo,
    CASE
        WHEN :metric_key = 'ln_patients' THEN m.number_of_unique_patients_diagnosed
        WHEN :metric_key = 'saphnelo' THEN m.saphnelo
        WHEN :metric_key = 'benlysta_total' THEN COALESCE(m.benlysta_sc, 0) + COALESCE(m.benlysta_iv, 0)
        ELSE NULL
    END AS _sort_metric
FROM public.site s
LEFT JOIN public.personas site_persona
    ON site_persona.id = s.persona_id
   AND site_persona.tenant_id = s.tenant_id
LEFT JOIN site_metric_pivot m
    ON m.site_id = s.site_id
WHERE s.tenant_id = :tenant_id
  AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
  AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
  AND {_SITE_ROW_PERSONA_FILTER}
  AND {_SITE_USER_ALIGNMENT_FILTER}
  AND (
      (:metric_key = 'ln_patients' AND m.number_of_unique_patients_diagnosed > 0)
   OR (:metric_key = 'saphnelo' AND m.saphnelo > 0)
   OR (:metric_key = 'benlysta_total' AND (COALESCE(m.benlysta_sc, 0) + COALESCE(m.benlysta_iv, 0)) > 0)
  )
ORDER BY _sort_metric DESC NULLS LAST
LIMIT :limit
"""


def get_top_sites_by_metric(
    user_id: str,
    metric: Literal["ln_patients", "saphnelo", "benlysta_total"],
    limit: int = 10,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> list[dict]:
    """Top sites in territory ordered by the named metric (desc, strictly positive)."""
    from sqlalchemy import text

    if metric not in _SITE_METRIC_METRIC_NAMES:
        logger.error("get_top_sites_by_metric invalid metric=%s", metric)
        return []

    session = _open_session()
    try:
        scope_getter = (
            _get_proactive_query_scope if proactive_scope else _get_persona_query_scope
        )
        scope = scope_getter(session, user_id, tenant_id, persona)
        if scope is None:
            return []
        result = session.execute(
            text(_TOP_SITES_BY_METRIC_SQL),
            _scope_params(scope, user_id=user_id, metric_key=metric, limit=int(limit)),
        )
        rows = _rows_as_dicts(result)
        for row in rows:
            row.pop("_sort_metric", None)
        return rows
    except Exception as exc:
        logger.error(
            "get_top_sites_by_metric failed user_id=%s metric=%s err=%s",
            user_id,
            metric,
            exc,
        )
        return []
    finally:
        session.close()


_SCOPED_HCPS_FOR_STATIC_CONTEXT_SQL = f"""
WITH hcp_metric_pivot AS (
    SELECT
        hcp_id,
        MAX(CASE WHEN metric_name = 'TOTAL DIAGNOSED LN PATIENTS' THEN metric_value END) AS total_diagnosed_ln_patient_count,
        MAX(CASE WHEN metric_name = 'ADVANCED THERAPY LN PATIENTS' THEN metric_value END) AS advanced_therapy_for_ln_patients_count,
        MAX(CASE WHEN metric_name = 'STANDARD THERAPY LN PATIENTS' THEN metric_value END) AS standard_therapy_for_ln_patients_count,
        MAX(CASE WHEN metric_name = 'BENLYSTA SC' THEN metric_value END) AS benlysta_sc,
        MAX(CASE WHEN metric_name = 'BENLYSTA IV' THEN metric_value END) AS benlysta_iv,
        MAX(CASE WHEN metric_name = 'RTX OR BIOSIMILARS' THEN metric_value END) AS rtx_or_biosimilars,
        MAX(CASE WHEN metric_name = 'SAPHNELO' THEN metric_value END) AS saphnelo
    FROM public.hcp_metrics
    WHERE tenant_id = :tenant_id
      AND hcp_id IS NOT NULL
    GROUP BY hcp_id
)
SELECT
    h.source_hcp_id AS hcp_mdm_id,
    h.full_name AS hcp_name,
    h.primary_specialty AS primary_phyn_spcl_desc,
    h.ecosystem_name AS hcp_ecosystem_name,
    s.site_name,
    s.city AS site_city,
    s.state AS site_state,
    COALESCE(alignment.priority_tier, s.account_priority) AS account_priority,
    m.total_diagnosed_ln_patient_count,
    m.advanced_therapy_for_ln_patients_count,
    m.standard_therapy_for_ln_patients_count,
    m.benlysta_sc,
    m.benlysta_iv,
    m.rtx_or_biosimilars,
    m.saphnelo
FROM public.hcp h
LEFT JOIN public.personas hcp_persona
    ON hcp_persona.id = h.persona_id
   AND hcp_persona.tenant_id = h.tenant_id
LEFT JOIN public.hcp_affiliation af
    ON af.hcp_id = h.hcp_id AND af.is_primary IS TRUE
LEFT JOIN public.site s
    ON s.site_id = af.site_id
LEFT JOIN LATERAL (
    SELECT a.priority_tier
    FROM public.field_hcp_alignment a
    LEFT JOIN public.users alignment_user
        ON alignment_user.id = a.user_id
    WHERE a.tenant_id = :tenant_id
      AND a.hcp_id = h.hcp_id
      AND COALESCE(a.is_current, TRUE)
    ORDER BY
        (COALESCE(alignment_user.provider_user_id, a.territory_id) = :user_id) DESC,
        a.priority_tier NULLS LAST
    LIMIT 1
) alignment ON TRUE
LEFT JOIN hcp_metric_pivot m
    ON m.hcp_id = h.hcp_id
WHERE h.tenant_id = :tenant_id
  AND (:tenant_wide_access OR h.ecosystem_name = ANY(:eco_names))
  AND {_HCP_ROW_PERSONA_FILTER}
  AND {_HCP_USER_ALIGNMENT_FILTER}
ORDER BY h.full_name NULLS LAST, h.source_hcp_id NULLS LAST
LIMIT :limit
"""


def get_scoped_hcps_for_static_context(
    user_id: str,
    limit: int = 10,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> list[dict]:
    """Small persona-scoped HCP sample for prompt context."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope_getter = (
            _get_proactive_query_scope if proactive_scope else _get_persona_query_scope
        )
        scope = scope_getter(session, user_id, tenant_id, persona)
        if scope is None:
            return []
        result = session.execute(
            text(_SCOPED_HCPS_FOR_STATIC_CONTEXT_SQL),
            _scope_params(scope, user_id=user_id, limit=int(limit)),
        )
        return _rows_as_dicts(result)
    except Exception as exc:
        logger.error(
            "get_scoped_hcps_for_static_context failed user_id=%s err=%s",
            user_id,
            exc,
        )
        return []
    finally:
        session.close()


_SCOPED_SITES_FOR_STATIC_CONTEXT_SQL = f"""
WITH site_metric_pivot AS (
    SELECT
        site_id,
        MAX(CASE WHEN metric_name = 'NUMBER OF UNIQUE PATIENTS DIAGNOSED' THEN metric_value END) AS number_of_unique_patients_diagnosed,
        MAX(CASE WHEN metric_name = 'NUMBER OF UNIQUE STANDARD THERAPY PATIENTS' THEN metric_value END) AS number_of_unique_standard_therapy_patients,
        MAX(CASE WHEN metric_name = 'NUMBER OF UNIQUE ADVANCED THERAPY PATIENTS' THEN metric_value END) AS number_of_unique_advanced_therapy_patients,
        MAX(CASE WHEN metric_name = 'NUMBER OF ALL RHEUMS' THEN metric_value END) AS number_of_all_rheums,
        MAX(CASE WHEN metric_name = 'NUMBER OF ALL NEPHS' THEN metric_value END) AS number_of_all_nephs,
        MAX(CASE WHEN metric_name = 'TOTAL NUMBER OF HCP' THEN metric_value END) AS total_number_of_hcp,
        MAX(CASE WHEN metric_name = 'BENLYSTA SC' THEN metric_value END) AS benlysta_sc,
        MAX(CASE WHEN metric_name = 'BENLYSTA IV' THEN metric_value END) AS benlysta_iv,
        MAX(CASE WHEN metric_name = 'RTX OR BIOSIMILARS' THEN metric_value END) AS rtx_or_biosimilars,
        MAX(CASE WHEN metric_name = 'SAPHNELO' THEN metric_value END) AS saphnelo
    FROM public.hcp_metrics
    WHERE tenant_id = :tenant_id
      AND site_id IS NOT NULL
    GROUP BY site_id
)
SELECT
    s.source_site_id AS site_mdm_id,
    s.site_name,
    s.address_line_1 AS site_address_1,
    s.city AS site_city,
    s.state AS site_state,
    s.postal_code AS site_zip,
    s.site_type,
    s.site_sub_type,
    s.account_priority,
    m.number_of_unique_patients_diagnosed,
    m.number_of_unique_standard_therapy_patients,
    m.number_of_unique_advanced_therapy_patients,
    m.total_number_of_hcp,
    m.number_of_all_rheums,
    m.number_of_all_nephs,
    m.benlysta_sc,
    m.benlysta_iv,
    m.rtx_or_biosimilars,
    m.saphnelo
FROM public.site s
LEFT JOIN public.personas site_persona
    ON site_persona.id = s.persona_id
   AND site_persona.tenant_id = s.tenant_id
LEFT JOIN site_metric_pivot m
    ON m.site_id = s.site_id
WHERE s.tenant_id = :tenant_id
  AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
  AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
  AND {_SITE_ROW_PERSONA_FILTER}
  AND {_SITE_USER_ALIGNMENT_FILTER}
ORDER BY s.site_name NULLS LAST, s.source_site_id NULLS LAST
LIMIT :limit
"""


def get_scoped_sites_for_static_context(
    user_id: str,
    limit: int = 10,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> list[dict]:
    """Small persona-scoped site sample for prompt context."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope_getter = (
            _get_proactive_query_scope if proactive_scope else _get_persona_query_scope
        )
        scope = scope_getter(session, user_id, tenant_id, persona)
        if scope is None:
            return []
        result = session.execute(
            text(_SCOPED_SITES_FOR_STATIC_CONTEXT_SQL),
            _scope_params(scope, user_id=user_id, limit=int(limit)),
        )
        return _rows_as_dicts(result)
    except Exception as exc:
        logger.error(
            "get_scoped_sites_for_static_context failed user_id=%s err=%s",
            user_id,
            exc,
        )
        return []
    finally:
        session.close()


_LAST_TAM_INTERACTIONS_SQL = f"""
SELECT
    TO_CHAR(i.interaction_ts AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS') AS crm_call_datetime,
    COALESCE(i.source_hcp_id, h.source_hcp_id) AS mdm_id,
    COALESCE(i.source_hcp_id, h.source_hcp_id) AS hcp_mdm_id,
    h.full_name AS hcp_name,
    COALESCE(
        i.source_persona_name,
        NULLIF(TRIM(CONCAT_WS(' ', interaction_user.first_name, interaction_user.last_name)), ''),
        interaction_user.provider_user_id
    ) AS crm_user_name,
    h.primary_specialty AS primary_phyn_spcl_desc,
    s.site_name,
    s.city AS site_city,
    i.topic AS crm_call_topic,
    COALESCE(i.source_product_name, pr.brand_name) AS crm_product_name,
    i.notes AS crm_call_notes,
    i.aggregated_notes,
    i.insight_text AS crm_insight_text
FROM public.hcp_interactions i
LEFT JOIN public.hcp h ON h.hcp_id = i.hcp_id
LEFT JOIN public.site s ON s.site_id = i.site_id
LEFT JOIN public.personas hcp_persona
    ON hcp_persona.id = h.persona_id
   AND hcp_persona.tenant_id = h.tenant_id
LEFT JOIN public.personas site_persona
    ON site_persona.id = s.persona_id
   AND site_persona.tenant_id = s.tenant_id
LEFT JOIN public.users interaction_user ON interaction_user.id = i.user_id
LEFT JOIN public.product pr ON pr.product_id = i.product_id
WHERE i.tenant_id = :tenant_id
  AND {_INTERACTION_ROW_PERSONA_FILTER}
  AND (
      :tenant_wide_access
      OR COALESCE(i.source_ecosystem_name, h.ecosystem_name, s.ecosystem_name) = ANY(:eco_names)
  )
  AND {_INTERACTION_USER_ALIGNMENT_FILTER}
ORDER BY i.interaction_ts DESC NULLS LAST
LIMIT :limit
"""


def get_last_tam_interactions(
    user_id: str,
    limit: int = 10,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> list[dict]:
    """Most recent persona-scoped interactions joined with HCP + site."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope_getter = (
            _get_proactive_query_scope if proactive_scope else _get_persona_query_scope
        )
        scope = scope_getter(
            session,
            user_id,
            tenant_id,
            persona,
            require_ecosystems=(
                _normalize_persona_code(persona) == "msl"
                if proactive_scope
                else _normalize_persona_code(persona) != "tam"
            ),
        )
        if scope is None:
            return []
        result = session.execute(
            text(_LAST_TAM_INTERACTIONS_SQL),
            _scope_params(scope, user_id=user_id, limit=int(limit)),
        )
        return _rows_as_dicts(result)
    except Exception as exc:
        logger.error("get_last_tam_interactions failed user_id=%s err=%s", user_id, exc)
        return []
    finally:
        session.close()


_HCP_CARD_INTERACTIONS_SQL = f"""
SELECT
    i.source_interaction_id AS crm_call_id,
    COALESCE(i.source_hcp_id, h.source_hcp_id) AS mdm_id,
    h.full_name AS crm_account_name,
    TO_CHAR(i.interaction_ts AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS') AS crm_call_datetime,
    TO_CHAR(i.interaction_ts AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS call_date,
    COALESCE(i.source_ecosystem_name, h.ecosystem_name, s.ecosystem_name) AS crm_ecosystem_name,
    COALESCE(i.source_persona_id, interaction_user.provider_user_id) AS crm_user_id,
    COALESCE(
        i.source_persona_name,
        NULLIF(TRIM(CONCAT_WS(' ', interaction_user.first_name, interaction_user.last_name)), ''),
        interaction_user.provider_user_id
    ) AS crm_user_name,
    i.topic AS crm_call_topic,
    COALESCE(i.source_product_name, pr.brand_name) AS crm_product_name,
    i.notes AS crm_call_notes,
    i.aggregated_notes AS crm_insight_text
FROM public.hcp_interactions i
LEFT JOIN public.hcp h ON h.hcp_id = i.hcp_id
LEFT JOIN public.site s ON s.site_id = i.site_id
LEFT JOIN public.personas hcp_persona
    ON hcp_persona.id = h.persona_id
   AND hcp_persona.tenant_id = h.tenant_id
LEFT JOIN public.personas site_persona
    ON site_persona.id = s.persona_id
   AND site_persona.tenant_id = s.tenant_id
LEFT JOIN public.users interaction_user ON interaction_user.id = i.user_id
LEFT JOIN public.product pr ON pr.product_id = i.product_id
WHERE i.tenant_id = :tenant_id
  AND COALESCE(i.source_hcp_id, h.source_hcp_id) = :hcp_mdm_id
  AND {_INTERACTION_VISIBLE_PERSONAS_FILTER}
  AND (
      :tenant_wide_access
      OR COALESCE(i.source_ecosystem_name, h.ecosystem_name, s.ecosystem_name) = ANY(:eco_names)
  )
  AND {_INTERACTION_USER_ALIGNMENT_FILTER}
ORDER BY i.interaction_ts DESC NULLS LAST
LIMIT :limit
"""


_SITE_CARD_INTERACTIONS_SQL = f"""
SELECT
    i.source_interaction_id AS crm_call_id,
    COALESCE(i.source_hcp_id, h.source_hcp_id) AS mdm_id,
    h.full_name AS crm_account_name,
    TO_CHAR(i.interaction_ts AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS') AS crm_call_datetime,
    TO_CHAR(i.interaction_ts AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS call_date,
    COALESCE(i.source_ecosystem_name, h.ecosystem_name, s.ecosystem_name) AS crm_ecosystem_name,
    COALESCE(i.source_persona_id, interaction_user.provider_user_id) AS crm_user_id,
    COALESCE(
        i.source_persona_name,
        NULLIF(TRIM(CONCAT_WS(' ', interaction_user.first_name, interaction_user.last_name)), ''),
        interaction_user.provider_user_id
    ) AS crm_user_name,
    i.topic AS crm_call_topic,
    COALESCE(i.source_product_name, pr.brand_name) AS crm_product_name,
    i.notes AS crm_call_notes,
    i.aggregated_notes AS crm_insight_text
FROM public.hcp_interactions i
LEFT JOIN public.hcp h ON h.hcp_id = i.hcp_id
LEFT JOIN public.site s ON s.site_id = i.site_id
LEFT JOIN public.personas hcp_persona
    ON hcp_persona.id = h.persona_id
   AND hcp_persona.tenant_id = h.tenant_id
LEFT JOIN public.personas site_persona
    ON site_persona.id = s.persona_id
   AND site_persona.tenant_id = s.tenant_id
LEFT JOIN public.users interaction_user ON interaction_user.id = i.user_id
LEFT JOIN public.product pr ON pr.product_id = i.product_id
WHERE i.tenant_id = :tenant_id
  AND s.source_site_id = :site_mdm_id
  AND {_INTERACTION_VISIBLE_PERSONAS_FILTER}
  AND (
      :tenant_wide_access
      OR COALESCE(i.source_ecosystem_name, h.ecosystem_name, s.ecosystem_name) = ANY(:eco_names)
  )
  AND {_INTERACTION_USER_ALIGNMENT_FILTER}
ORDER BY i.interaction_ts DESC NULLS LAST
LIMIT :limit
"""


_HCP_CARD_LATEST_INTERACTION_DATES_SQL = f"""
SELECT
    COALESCE(i.source_hcp_id, h.source_hcp_id) AS hcp_mdm_id,
    TO_CHAR(MAX(i.interaction_ts) AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS') AS last_interaction_date
FROM public.hcp_interactions i
LEFT JOIN public.hcp h ON h.hcp_id = i.hcp_id
LEFT JOIN public.site s ON s.site_id = i.site_id
LEFT JOIN public.personas hcp_persona
    ON hcp_persona.id = h.persona_id
   AND hcp_persona.tenant_id = h.tenant_id
LEFT JOIN public.personas site_persona
    ON site_persona.id = s.persona_id
   AND site_persona.tenant_id = s.tenant_id
WHERE i.tenant_id = :tenant_id
  AND COALESCE(i.source_hcp_id, h.source_hcp_id) = ANY(:hcp_mdm_ids)
  AND {_INTERACTION_VISIBLE_PERSONAS_FILTER}
  AND (
      :tenant_wide_access
      OR COALESCE(i.source_ecosystem_name, h.ecosystem_name, s.ecosystem_name) = ANY(:eco_names)
  )
  AND {_INTERACTION_USER_ALIGNMENT_FILTER}
GROUP BY COALESCE(i.source_hcp_id, h.source_hcp_id)
"""


def get_hcp_card_interactions(
    user_id: str,
    hcp_mdm_id: Any,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    visible_personas: Optional[list[str]] = None,
    limit: int = 100,
    territory_scope: Optional[str] = "region",
    raise_on_error: bool = False,
) -> list[dict]:
    """Structured interaction rows for the HCP card under viewer visibility rules."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope = _get_directory_query_scope(
            session, user_id, tenant_id, persona, territory_scope
        )
        if scope is None:
            return []
        result = session.execute(
            text(_HCP_CARD_INTERACTIONS_SQL),
            _scope_params(
                scope,
                user_id=user_id,
                hcp_mdm_id=str(hcp_mdm_id),
                visible_interaction_personas=visible_personas
                or visible_interaction_personas(persona),
                limit=max(1, min(int(limit), 500)),
            ),
        )
        return _rows_as_dicts(result)
    except Exception as exc:
        logger.error(
            "get_hcp_card_interactions failed user_id=%s hcp_mdm_id=%s err=%s",
            user_id,
            hcp_mdm_id,
            exc,
        )
        if raise_on_error:
            raise
        return []
    finally:
        session.close()


def get_site_card_interactions(
    user_id: str,
    site_mdm_id: Any,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    visible_personas: Optional[list[str]] = None,
    limit: int = 100,
    territory_scope: Optional[str] = "region",
    raise_on_error: bool = False,
) -> list[dict]:
    """Structured interaction rows for an account/site card under viewer visibility rules."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope = _get_directory_query_scope(
            session, user_id, tenant_id, persona, territory_scope
        )
        if scope is None:
            return []
        result = session.execute(
            text(_SITE_CARD_INTERACTIONS_SQL),
            _scope_params(
                scope,
                user_id=user_id,
                site_mdm_id=str(site_mdm_id),
                visible_interaction_personas=visible_personas
                or visible_interaction_personas(persona),
                limit=max(1, min(int(limit), 500)),
            ),
        )
        return _rows_as_dicts(result)
    except Exception as exc:
        logger.error(
            "get_site_card_interactions failed user_id=%s site_mdm_id=%s err=%s",
            user_id,
            site_mdm_id,
            exc,
        )
        if raise_on_error:
            raise
        return []
    finally:
        session.close()


def get_hcp_card_latest_interaction_dates(
    user_id: str,
    hcp_mdm_ids: list[Any],
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    visible_personas: Optional[list[str]] = None,
    territory_scope: Optional[str] = "region",
    raise_on_error: bool = False,
) -> dict[str, str]:
    """Latest structured interaction date per HCP under viewer visibility rules."""
    from sqlalchemy import text

    mdm_ids = _normalize_mdm_id_list(hcp_mdm_ids)
    if not mdm_ids:
        return {}

    session = _open_session()
    try:
        scope = _get_directory_query_scope(
            session, user_id, tenant_id, persona, territory_scope
        )
        if scope is None:
            return {}
        result = session.execute(
            text(_HCP_CARD_LATEST_INTERACTION_DATES_SQL),
            _scope_params(
                scope,
                user_id=user_id,
                hcp_mdm_ids=mdm_ids,
                visible_interaction_personas=visible_personas
                or visible_interaction_personas(persona),
            ),
        )
        return {
            str(row["hcp_mdm_id"]): row["last_interaction_date"]
            for row in _rows_as_dicts(result)
            if row.get("hcp_mdm_id") is not None
            and row.get("last_interaction_date") is not None
        }
    except Exception as exc:
        logger.error(
            "get_hcp_card_latest_interaction_dates failed user_id=%s err=%s",
            user_id,
            exc,
        )
        if raise_on_error:
            raise
        return {}
    finally:
        session.close()


def get_recent_interactions_for_static_context(
    user_id: str,
    limit: int = 10,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> list[dict]:
    """Persona-aware wrapper used by prompt static context builders."""
    return get_last_tam_interactions(
        user_id=user_id,
        limit=limit,
        tenant_id=tenant_id,
        persona=persona,
        proactive_scope=proactive_scope,
    )


_SCOPED_PUBLICATIONS_CTE = (
    """
WITH scoped_hcps AS (
    SELECT DISTINCT ON (hcp_mdm_id)
        scoped_hcp_id,
        source_hcp_id,
        hcp_mdm_id,
        hcp_name,
        primary_phyn_spcl_desc
    FROM (
        SELECT
            h.hcp_id AS scoped_hcp_id,
            NULLIF(h.source_hcp_id, '') AS source_hcp_id,
            COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT) AS hcp_mdm_id,
            h.full_name AS hcp_name,
            h.primary_specialty AS primary_phyn_spcl_desc
        FROM public.hcp h
        LEFT JOIN public.personas hcp_persona
            ON hcp_persona.id = h.persona_id
           AND hcp_persona.tenant_id = h.tenant_id
        WHERE h.tenant_id = :tenant_id
          AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :row_persona
          AND (:tenant_wide_access OR h.ecosystem_name = ANY(:eco_names))
          AND """
    + _HCP_USER_ALIGNMENT_FILTER
    + r"""
    ) scoped
    ORDER BY hcp_mdm_id, hcp_name NULLS LAST, scoped_hcp_id
),
publication_facts_raw AS (
    SELECT
        scoped_hcp.hcp_mdm_id,
        scoped_hcp.scoped_hcp_id,
        scoped_hcp.hcp_name,
        COALESCE(p.publication_id_external, p.hcp_publication_id::TEXT) AS publication_identity,
        p.publication_id_external,
        p.publication_title,
        p.journal_name,
        p.publication_date,
        p.pub_url,
        COALESCE(p.is_clinical_trial, FALSE) AS is_clinical_trial,
        p.nct_id,
        p.trial_sponsor,
        p.trial_phase,
        p.total_coauthors,
        'LUPUS_NEPHRITIS' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_lupus_nephritis,
        'IMMUNOLOGY' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_immunology,
        'RHEUMATOLOGY' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_rheumatology,
        'NEPHROLOGY' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_nephrology,
        ROW_NUMBER() OVER (
            PARTITION BY
                scoped_hcp.hcp_mdm_id,
                COALESCE(p.publication_id_external, p.hcp_publication_id::TEXT)
            ORDER BY p.publication_date DESC, p.hcp_publication_id
        ) AS dedupe_rank
    FROM scoped_hcps scoped_hcp
    JOIN public.hcp publication_hcp
        ON publication_hcp.tenant_id = :tenant_id
       AND (
           (
               scoped_hcp.source_hcp_id IS NOT NULL
               AND publication_hcp.source_hcp_id = scoped_hcp.source_hcp_id
           )
           OR (
               scoped_hcp.source_hcp_id IS NULL
               AND publication_hcp.hcp_id = scoped_hcp.scoped_hcp_id
           )
       )
    JOIN public.hcp_publication p
        ON p.hcp_id = publication_hcp.hcp_id
       AND p.tenant_id = publication_hcp.tenant_id
    WHERE p.tenant_id = :tenant_id
      AND p.publication_date IS NOT NULL
      AND p.publication_date <= CURRENT_DATE
),
publication_facts AS (
    SELECT
        hcp_mdm_id,
        scoped_hcp_id,
        hcp_name,
        publication_identity,
        publication_id_external,
        publication_title,
        journal_name,
        publication_date,
        pub_url,
        is_clinical_trial,
        nct_id,
        trial_sponsor,
        trial_phase,
        total_coauthors,
        is_lupus_nephritis,
        is_immunology,
        is_rheumatology,
        is_nephrology
    FROM publication_facts_raw
    WHERE dedupe_rank = 1
)
"""
)

_PUBLICATION_FACTS_PIPELINE = r"""
publication_facts_raw AS (
    SELECT
        scoped_hcp.hcp_mdm_id,
        scoped_hcp.scoped_hcp_id,
        scoped_hcp.hcp_name,
        COALESCE(p.publication_id_external, p.hcp_publication_id::TEXT) AS publication_identity,
        p.publication_id_external,
        p.publication_title,
        p.journal_name,
        p.publication_date,
        p.pub_url,
        COALESCE(p.is_clinical_trial, FALSE) AS is_clinical_trial,
        p.nct_id,
        p.trial_sponsor,
        p.trial_phase,
        p.total_coauthors,
        'LUPUS_NEPHRITIS' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_lupus_nephritis,
        'IMMUNOLOGY' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_immunology,
        'RHEUMATOLOGY' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_rheumatology,
        'NEPHROLOGY' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_nephrology,
        ROW_NUMBER() OVER (
            PARTITION BY
                scoped_hcp.hcp_mdm_id,
                COALESCE(p.publication_id_external, p.hcp_publication_id::TEXT)
            ORDER BY p.publication_date DESC, p.hcp_publication_id
        ) AS dedupe_rank
    FROM scoped_hcps scoped_hcp
    JOIN public.hcp publication_hcp
        ON publication_hcp.tenant_id = :tenant_id
       AND (
           (
               scoped_hcp.source_hcp_id IS NOT NULL
               AND publication_hcp.source_hcp_id = scoped_hcp.source_hcp_id
           )
           OR (
               scoped_hcp.source_hcp_id IS NULL
               AND publication_hcp.hcp_id = scoped_hcp.scoped_hcp_id
           )
       )
    JOIN public.hcp_publication p
        ON p.hcp_id = publication_hcp.hcp_id
       AND p.tenant_id = publication_hcp.tenant_id
    WHERE p.tenant_id = :tenant_id
      AND p.publication_date IS NOT NULL
      AND p.publication_date <= CURRENT_DATE
),
publication_facts AS (
    SELECT
        hcp_mdm_id,
        scoped_hcp_id,
        hcp_name,
        publication_identity,
        publication_id_external,
        publication_title,
        journal_name,
        publication_date,
        pub_url,
        is_clinical_trial,
        nct_id,
        trial_sponsor,
        trial_phase,
        total_coauthors,
        is_lupus_nephritis,
        is_immunology,
        is_rheumatology,
        is_nephrology
    FROM publication_facts_raw
    WHERE dedupe_rank = 1
)
"""

_HCP_PUBLICATION_COUNTS_CTE = """
, hcp_publication_counts AS (
    SELECT
        hcp_mdm_id,
        COUNT(*) AS publication_count
    FROM publication_facts
    GROUP BY hcp_mdm_id
)
"""

_SCOPED_PUBLICATIONS_CTE_WITH_MDM_FILTER = _SCOPED_PUBLICATIONS_CTE.replace(
    "          AND " + _HCP_USER_ALIGNMENT_FILTER,
    "          AND COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT) = ANY(:mdm_ids)\n"
    "          AND "
    "" + _HCP_USER_ALIGNMENT_FILTER,
)

_HCP_PUBLICATION_COUNTS_BY_MDM_IDS_SQL = (
    _SCOPED_PUBLICATIONS_CTE_WITH_MDM_FILTER
    + _HCP_PUBLICATION_COUNTS_CTE
    + """
SELECT hcp_mdm_id, publication_count
FROM hcp_publication_counts
"""
)


def _publication_scope_params(
    scope: _PersonaQueryScope, user_id: str, **extra: Any
) -> dict[str, Any]:
    return {
        "tenant_id": scope.tenant_uuid,
        "eco_names": scope.eco_names,
        "row_persona": scope.row_persona,
        "tenant_wide_access": scope.tenant_wide_access,
        "require_user_hcp_alignment": scope.require_user_hcp_alignment,
        "user_id": user_id,
        **extra,
    }


def _normalize_mdm_id_list(mdm_ids: list[Any]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for value in mdm_ids:
        if value is None:
            continue
        key = str(value).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        normalized.append(key)
    return normalized


def _fetch_hcp_publication_counts_by_mdm_ids(
    session,
    scope: _PersonaQueryScope,
    user_id: str,
    mdm_ids: list[Any],
    *,
    raise_on_error: bool = False,
) -> dict[str, int]:
    """Publication counts for a page of HCPs (avoids tenant-wide publication CTE on list)."""
    keys = _normalize_mdm_id_list(mdm_ids)
    if not keys:
        return {}

    from sqlalchemy import text

    try:
        result = session.execute(
            text(_HCP_PUBLICATION_COUNTS_BY_MDM_IDS_SQL),
            _publication_scope_params(scope, user_id, mdm_ids=keys),
        )
        return {
            str(row["hcp_mdm_id"]): int(row["publication_count"])
            for row in _rows_as_dicts(result)
            if row.get("hcp_mdm_id") is not None
        }
    except Exception as exc:
        logger.error(
            "_fetch_hcp_publication_counts_by_mdm_ids failed user_id=%s err=%s",
            user_id,
            exc,
        )
        if raise_on_error:
            raise
        return {}


def _attach_hcp_publication_counts(rows: list[dict], counts: dict[str, int]) -> None:
    for row in rows:
        key = str(row.get("hcp_mdm_id") or "").strip()
        row["publication_count"] = counts.get(key, 0) if key else 0


def _build_msl_hcp_list_publication_with_clause(from_sql: str, where_sql: str) -> str:
    """Publication pipeline scoped to directory filters (sortable paginated MSL list)."""
    return f"""
WITH directory_hcps AS (
    SELECT
        h.hcp_id AS scoped_hcp_id,
        NULLIF(h.source_hcp_id, '') AS source_hcp_id,
        COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT) AS hcp_mdm_id,
        h.full_name AS hcp_name,
        h.primary_specialty AS primary_phyn_spcl_desc
    {from_sql}
    WHERE {where_sql}
),
scoped_hcps AS (
    SELECT DISTINCT ON (hcp_mdm_id)
        scoped_hcp_id,
        source_hcp_id,
        hcp_mdm_id,
        hcp_name,
        primary_phyn_spcl_desc
    FROM directory_hcps
    ORDER BY hcp_mdm_id, hcp_name NULLS LAST, scoped_hcp_id
),
{_PUBLICATION_FACTS_PIPELINE.strip()}
{_HCP_PUBLICATION_COUNTS_CTE.strip()}
"""


_HCP_PUBLICATION_SUMMARY_SQL = (
    _SCOPED_PUBLICATIONS_CTE.replace(
        "    ) scoped\n    ORDER BY hcp_mdm_id, hcp_name NULLS LAST, scoped_hcp_id\n),",
        "          AND COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT) = :hcp_mdm_id\n"
        "    ) scoped\n    ORDER BY hcp_mdm_id, hcp_name NULLS LAST, scoped_hcp_id\n),",
    )
    + """
SELECT
    COUNT(*) AS total_publications,
    COUNT(*) FILTER (WHERE is_lupus_nephritis) AS lupus_nephritis_publications,
    COUNT(*) FILTER (WHERE is_clinical_trial) AS clinical_trial_publications,
    TO_CHAR(MAX(publication_date), 'YYYY-MM-DD') AS latest_publication_date,
    (
        ARRAY_AGG(
            publication_title
            ORDER BY publication_date DESC NULLS LAST, publication_id_external NULLS LAST
        )
    )[1] AS latest_publication_title,
    (
        ARRAY_AGG(
            journal_name
            ORDER BY publication_date DESC NULLS LAST, publication_id_external NULLS LAST
        )
    )[1] AS latest_publication_journal
FROM publication_facts
"""
)

_HCP_RECENT_PUBLICATIONS_SQL = (
    _SCOPED_PUBLICATIONS_CTE.replace(
        "    ) scoped\n    ORDER BY hcp_mdm_id, hcp_name NULLS LAST, scoped_hcp_id\n),",
        "          AND COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT) = :hcp_mdm_id\n"
        "    ) scoped\n    ORDER BY hcp_mdm_id, hcp_name NULLS LAST, scoped_hcp_id\n),",
    )
    + """
SELECT
    publication_title,
    journal_name,
    TO_CHAR(publication_date, 'YYYY-MM-DD') AS publication_date,
    pub_url
FROM publication_facts
ORDER BY publication_date DESC NULLS LAST, publication_id_external NULLS LAST
LIMIT :limit
"""
)

_SITE_PUBLICATION_SUMMARY_SQL = (
    _SCOPED_PUBLICATIONS_CTE
    + """
, site_scoped_publications AS (
    SELECT
        sp.hcp_mdm_id,
        sp.publication_identity,
        sp.publication_title,
        sp.journal_name,
        sp.publication_date,
        sp.publication_id_external,
        sp.is_lupus_nephritis,
        sp.is_clinical_trial
    FROM publication_facts sp
    JOIN public.hcp h
        ON h.tenant_id = :tenant_id
       AND COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT) = sp.hcp_mdm_id
    JOIN public.hcp_affiliation af
        ON af.hcp_id = h.hcp_id
       AND af.tenant_id = h.tenant_id
       AND af.is_primary IS TRUE
    JOIN public.site s
        ON s.site_id = af.site_id
       AND s.tenant_id = af.tenant_id
    WHERE s.source_site_id = :site_mdm_id
),
site_publication_dedup AS (
    SELECT DISTINCT ON (publication_identity)
        hcp_mdm_id,
        publication_identity,
        publication_title,
        journal_name,
        publication_date,
        publication_id_external,
        is_lupus_nephritis,
        is_clinical_trial
    FROM site_scoped_publications
    ORDER BY
        publication_identity,
        publication_date DESC NULLS LAST,
        publication_id_external NULLS LAST
),
hcp_pub_counts AS (
    SELECT COUNT(DISTINCT hcp_mdm_id) AS hcps_with_publications
    FROM site_scoped_publications
)
SELECT
    (SELECT hcps_with_publications FROM hcp_pub_counts) AS hcps_with_publications,
    COUNT(*) AS total_publications,
    COUNT(*) FILTER (WHERE is_lupus_nephritis) AS lupus_nephritis_publications,
    COUNT(*) FILTER (WHERE is_clinical_trial) AS clinical_trial_publications,
    TO_CHAR(MAX(publication_date), 'YYYY-MM-DD') AS latest_publication_date,
    (
        ARRAY_AGG(
            publication_title
            ORDER BY publication_date DESC NULLS LAST, publication_id_external NULLS LAST
        )
    )[1] AS latest_publication_title,
    (
        ARRAY_AGG(
            journal_name
            ORDER BY publication_date DESC NULLS LAST, publication_id_external NULLS LAST
        )
    )[1] AS latest_publication_journal
FROM site_publication_dedup
"""
)


# Legacy tenant-wide publication pipeline (prefer directory-scoped / deferred paths).
_HCP_LIST_PUBLICATION_COUNT_CTE = _SCOPED_PUBLICATIONS_CTE + _HCP_PUBLICATION_COUNTS_CTE


# Account-level count CTE. Each publication is counted once per account even
# when several co-authors at that account authored it (COUNT(DISTINCT
# publication_identity)). Keep this fragment comma-free so callers can compose
# it safely whether another CTE or the final SELECT follows.
_SITE_LIST_PUBLICATION_COUNT_CTE = """
site_publication_counts AS (
    SELECT
        s.site_id,
        COUNT(DISTINCT sp.publication_identity) AS publication_count
    FROM publication_facts sp
    JOIN public.hcp h
        ON h.tenant_id = :tenant_id
       AND COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT) = sp.hcp_mdm_id
    JOIN public.hcp_affiliation af
        ON af.hcp_id = h.hcp_id
       AND af.tenant_id = h.tenant_id
       AND af.is_primary IS TRUE
    JOIN public.site s
        ON s.site_id = af.site_id
       AND s.tenant_id = af.tenant_id
    GROUP BY s.site_id
)
"""


def _build_msl_site_list_publication_with_clause(
    where_sql: str, site_metric_ctes: str
) -> str:
    """Publication pipeline scoped to filtered sites (sortable paginated MSL account list)."""
    return f"""
WITH directory_sites AS (
    SELECT s.site_id, s.source_site_id
    FROM public.site s
    LEFT JOIN public.personas site_persona
        ON site_persona.id = s.persona_id
       AND site_persona.tenant_id = s.tenant_id
    LEFT JOIN public.site c ON c.site_id = s.parent_site_id
    WHERE {where_sql}
),
scoped_hcps AS (
    SELECT DISTINCT ON (hcp_mdm_id)
        scoped_hcp_id,
        source_hcp_id,
        hcp_mdm_id,
        hcp_name,
        primary_phyn_spcl_desc
    FROM (
        SELECT
            h.hcp_id AS scoped_hcp_id,
            NULLIF(h.source_hcp_id, '') AS source_hcp_id,
            COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT) AS hcp_mdm_id,
            h.full_name AS hcp_name,
            h.primary_specialty AS primary_phyn_spcl_desc
        FROM public.hcp h
        LEFT JOIN public.personas hcp_persona
            ON hcp_persona.id = h.persona_id
           AND hcp_persona.tenant_id = h.tenant_id
        JOIN public.hcp_affiliation af
            ON af.hcp_id = h.hcp_id
           AND af.tenant_id = h.tenant_id
           AND af.is_primary IS TRUE
        JOIN directory_sites ds
            ON ds.site_id = af.site_id
        WHERE h.tenant_id = :tenant_id
          AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :row_persona
    ) scoped
    ORDER BY hcp_mdm_id, hcp_name NULLS LAST, scoped_hcp_id
),
{_PUBLICATION_FACTS_PIPELINE.strip()}
,
{_SITE_LIST_PUBLICATION_COUNT_CTE.strip()}
,
{_SITE_STATIC_METRIC_PIVOT_CTE.strip()}
{site_metric_ctes.strip()}
"""


_SITE_PUBLICATION_COUNTS_BY_MDM_IDS_SQL = f"""
WITH directory_sites AS (
    SELECT s.site_id, s.source_site_id
    FROM public.site s
    WHERE s.tenant_id = :tenant_id
      AND s.source_site_id = ANY(:site_mdm_ids)
),
scoped_hcps AS (
    SELECT DISTINCT ON (hcp_mdm_id)
        scoped_hcp_id,
        source_hcp_id,
        hcp_mdm_id,
        hcp_name,
        primary_phyn_spcl_desc
    FROM (
        SELECT
            h.hcp_id AS scoped_hcp_id,
            NULLIF(h.source_hcp_id, '') AS source_hcp_id,
            COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT) AS hcp_mdm_id,
            h.full_name AS hcp_name,
            h.primary_specialty AS primary_phyn_spcl_desc
        FROM public.hcp h
        LEFT JOIN public.personas hcp_persona
            ON hcp_persona.id = h.persona_id
           AND hcp_persona.tenant_id = h.tenant_id
        JOIN public.hcp_affiliation af
            ON af.hcp_id = h.hcp_id
           AND af.tenant_id = h.tenant_id
           AND af.is_primary IS TRUE
        JOIN directory_sites ds
            ON ds.site_id = af.site_id
        WHERE h.tenant_id = :tenant_id
          AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :row_persona
    ) scoped
    ORDER BY hcp_mdm_id, hcp_name NULLS LAST, scoped_hcp_id
),
{_PUBLICATION_FACTS_PIPELINE.strip()}
,
{_SITE_LIST_PUBLICATION_COUNT_CTE.strip()}
SELECT
    ds.source_site_id AS site_mdm_id,
    COALESCE(spc.publication_count, 0) AS publication_count
FROM directory_sites ds
LEFT JOIN site_publication_counts spc ON spc.site_id = ds.site_id
"""


def _fetch_site_publication_counts_by_mdm_ids(
    session,
    scope: _PersonaQueryScope,
    user_id: str,
    site_mdm_ids: list[Any],
    *,
    raise_on_error: bool = False,
) -> dict[str, int]:
    keys = _normalize_mdm_id_list(site_mdm_ids)
    if not keys:
        return {}

    from sqlalchemy import text

    try:
        result = session.execute(
            text(_SITE_PUBLICATION_COUNTS_BY_MDM_IDS_SQL),
            _publication_scope_params(scope, user_id, site_mdm_ids=keys),
        )
        return {
            str(row["site_mdm_id"]): int(row["publication_count"])
            for row in _rows_as_dicts(result)
            if row.get("site_mdm_id") is not None
        }
    except Exception as exc:
        logger.error(
            "_fetch_site_publication_counts_by_mdm_ids failed user_id=%s err=%s",
            user_id,
            exc,
        )
        if raise_on_error:
            raise
        return {}


def _attach_site_publication_counts(rows: list[dict], counts: dict[str, int]) -> None:
    for row in rows:
        key = str(row.get("site_mdm_id") or "").strip()
        row["publication_count"] = counts.get(key, 0) if key else 0


def get_hcp_publication_summary(
    user_id: str,
    hcp_mdm_id: Any,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    territory_scope: Optional[str] = "region",
    raise_on_error: bool = False,
) -> Optional[dict]:
    """Aggregate publication metrics for a single persona-scoped HCP."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope = _get_directory_query_scope(
            session, user_id, tenant_id, persona, territory_scope
        )
        if scope is None:
            return None
        result = session.execute(
            text(_HCP_PUBLICATION_SUMMARY_SQL),
            _publication_scope_params(scope, user_id, hcp_mdm_id=str(hcp_mdm_id)),
        )
        row = result.first()
        if row is None:
            return None
        summary = dict(row._mapping)
        return {
            "total_publications": int(summary.get("total_publications") or 0),
            "lupus_nephritis_publications": int(
                summary.get("lupus_nephritis_publications") or 0
            ),
            "clinical_trial_publications": int(
                summary.get("clinical_trial_publications") or 0
            ),
            "latest_publication_date": summary.get("latest_publication_date"),
            "latest_publication_title": summary.get("latest_publication_title"),
            "latest_publication_journal": summary.get("latest_publication_journal"),
        }
    except Exception as exc:
        logger.error(
            "get_hcp_publication_summary failed user_id=%s hcp_mdm_id=%s err=%s",
            user_id,
            hcp_mdm_id,
            exc,
        )
        if raise_on_error:
            raise
        return None
    finally:
        session.close()


_HCP_RECENT_PUBLICATIONS_DEFAULT_LIMIT = 5


def get_hcp_recent_publications(
    user_id: str,
    hcp_mdm_id: Any,
    limit: int = _HCP_RECENT_PUBLICATIONS_DEFAULT_LIMIT,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    territory_scope: Optional[str] = "region",
    raise_on_error: bool = False,
) -> list[dict]:
    """Recent persona-scoped publications for a single HCP (title, date, link)."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope = _get_directory_query_scope(
            session, user_id, tenant_id, persona, territory_scope
        )
        if scope is None:
            return []
        result = session.execute(
            text(_HCP_RECENT_PUBLICATIONS_SQL),
            _publication_scope_params(
                scope,
                user_id,
                hcp_mdm_id=str(hcp_mdm_id),
                limit=max(1, min(int(limit), 10)),
            ),
        )
        rows = [dict(row._mapping) for row in result]
        return [
            {
                "publication_title": row.get("publication_title") or "",
                "publication_date": row.get("publication_date"),
                "journal_name": row.get("journal_name"),
                "pub_url": row.get("pub_url"),
            }
            for row in rows
            if (row.get("publication_title") or "").strip() or row.get("pub_url")
        ]
    except Exception as exc:
        logger.error(
            "get_hcp_recent_publications failed user_id=%s hcp_mdm_id=%s err=%s",
            user_id,
            hcp_mdm_id,
            exc,
        )
        if raise_on_error:
            raise
        return []
    finally:
        session.close()


def get_site_publication_summary(
    user_id: str,
    site_mdm_id: Any,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    territory_scope: Optional[str] = "region",
    raise_on_error: bool = False,
) -> Optional[dict]:
    """Aggregate publication metrics for HCPs at a persona-scoped site."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope = _get_directory_query_scope(
            session, user_id, tenant_id, persona, territory_scope
        )
        if scope is None:
            return None
        result = session.execute(
            text(_SITE_PUBLICATION_SUMMARY_SQL),
            _publication_scope_params(scope, user_id, site_mdm_id=str(site_mdm_id)),
        )
        row = result.first()
        if row is None:
            return None
        summary = dict(row._mapping)
        return {
            "total_publications": int(summary.get("total_publications") or 0),
            "lupus_nephritis_publications": int(
                summary.get("lupus_nephritis_publications") or 0
            ),
            "clinical_trial_publications": int(
                summary.get("clinical_trial_publications") or 0
            ),
            "hcps_with_publications": int(summary.get("hcps_with_publications") or 0),
            "latest_publication_date": summary.get("latest_publication_date"),
            "latest_publication_title": summary.get("latest_publication_title"),
            "latest_publication_journal": summary.get("latest_publication_journal"),
        }
    except Exception as exc:
        logger.error(
            "get_site_publication_summary failed user_id=%s site_mdm_id=%s err=%s",
            user_id,
            site_mdm_id,
            exc,
        )
        if raise_on_error:
            raise
        return None
    finally:
        session.close()


_PUBLICATION_PRIMARY_SITE_JOIN = """
LEFT JOIN LATERAL (
    SELECT
        s.site_name,
        s.city AS site_city,
        s.state AS site_state
    FROM public.hcp_affiliation af
    JOIN public.site s
        ON s.site_id = af.site_id
       AND s.tenant_id = af.tenant_id
    WHERE af.hcp_id = scoped_hcp.scoped_hcp_id
      AND af.tenant_id = :tenant_id
      AND af.is_primary IS TRUE
    ORDER BY s.site_name NULLS LAST
    LIMIT 1
) primary_site ON TRUE
"""


_TOP_HCPS_BY_PUBLICATION_VOLUME_SELECT = (
    """
SELECT
    scoped_hcp.hcp_name,
    scoped_hcp.primary_phyn_spcl_desc,
    primary_site.site_name,
    primary_site.site_city,
    primary_site.site_state,
    ranked.total_publications,
    ranked.lupus_nephritis_publications,
    ranked.clinical_trial_publications,
    TO_CHAR(ranked.latest_publication_date, 'YYYY-MM-DD') AS latest_publication_date,
    ranked.latest_publication_title
FROM (
    SELECT ranked_facts.*
    FROM (
        SELECT
            hcp_mdm_id,
            scoped_hcp_id,
            hcp_name,
            COUNT(*) AS total_publications,
            COUNT(*) FILTER (WHERE is_lupus_nephritis) AS lupus_nephritis_publications,
            COUNT(*) FILTER (WHERE is_clinical_trial) AS clinical_trial_publications,
            MAX(publication_date) AS latest_publication_date,
            (
                ARRAY_AGG(
                    publication_title
                    ORDER BY publication_date DESC NULLS LAST, publication_id_external NULLS LAST
                )
            )[1] AS latest_publication_title
        FROM publication_facts
        GROUP BY hcp_mdm_id, scoped_hcp_id, hcp_name
    ) ranked_facts
    ORDER BY
        ranked_facts.total_publications DESC,
        ranked_facts.latest_publication_date DESC NULLS LAST,
        ranked_facts.hcp_name NULLS LAST
    LIMIT :limit
) ranked
JOIN scoped_hcps scoped_hcp
    ON scoped_hcp.hcp_mdm_id = ranked.hcp_mdm_id
   AND scoped_hcp.scoped_hcp_id = ranked.scoped_hcp_id
"""
    + _PUBLICATION_PRIMARY_SITE_JOIN
    + """
ORDER BY
    ranked.total_publications DESC,
    ranked.latest_publication_date DESC NULLS LAST,
    scoped_hcp.hcp_name NULLS LAST
"""
)
_TOP_HCPS_BY_PUBLICATION_VOLUME_SQL = (
    _SCOPED_PUBLICATIONS_CTE + _TOP_HCPS_BY_PUBLICATION_VOLUME_SELECT
)


def _execute_publication_query(
    sql: str,
    user_id: str,
    limit: int,
    tenant_id: Optional[str],
    persona: Optional[str],
    log_context: str,
    proactive_scope: bool = False,
) -> list[dict]:
    from sqlalchemy import text

    session = _open_session()
    try:
        scope_getter = (
            _get_proactive_query_scope if proactive_scope else _get_persona_query_scope
        )
        scope = scope_getter(
            session,
            user_id,
            tenant_id,
            persona,
            require_ecosystems=(
                _normalize_persona_code(persona) == "msl"
                if proactive_scope
                else _normalize_persona_code(persona) != "tam"
            ),
        )
        if scope is None:
            return []
        result = session.execute(
            text(sql),
            _scope_params(
                scope,
                user_id=user_id,
                limit=int(limit),
                persona=scope.persona_code,
            ),
        )
        return _rows_as_dicts(result)
    except Exception as exc:
        logger.error("%s failed user_id=%s err=%s", log_context, user_id, exc)
        return []
    finally:
        session.close()


def get_top_hcps_by_publication_volume(
    user_id: str,
    limit: int = 10,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> list[dict]:
    """Top persona-scoped HCPs by total publication volume."""
    return _execute_publication_query(
        _TOP_HCPS_BY_PUBLICATION_VOLUME_SQL,
        user_id,
        limit,
        tenant_id,
        persona,
        "get_top_hcps_by_publication_volume",
        proactive_scope=proactive_scope,
    )


_TOP_LUPUS_NEPHRITIS_PUBLICATION_HCPS_SELECT = (
    """
SELECT
    scoped_hcp.hcp_name,
    scoped_hcp.primary_phyn_spcl_desc,
    primary_site.site_name,
    primary_site.site_city,
    primary_site.site_state,
    ranked.total_publications,
    ranked.lupus_nephritis_publications,
    ranked.clinical_trial_publications,
    TO_CHAR(ranked.latest_lupus_nephritis_publication_date, 'YYYY-MM-DD')
        AS latest_lupus_nephritis_publication_date,
    ranked.latest_lupus_nephritis_publication_title
FROM (
    SELECT ranked_facts.*
    FROM (
        SELECT
            hcp_mdm_id,
            scoped_hcp_id,
            hcp_name,
            COUNT(*) AS total_publications,
            COUNT(*) FILTER (WHERE is_lupus_nephritis) AS lupus_nephritis_publications,
            COUNT(*) FILTER (WHERE is_clinical_trial) AS clinical_trial_publications,
            MAX(publication_date) FILTER (WHERE is_lupus_nephritis)
                AS latest_lupus_nephritis_publication_date,
            (
                ARRAY_AGG(
                    publication_title
                    ORDER BY publication_date DESC NULLS LAST, publication_id_external NULLS LAST
                ) FILTER (WHERE is_lupus_nephritis)
            )[1] AS latest_lupus_nephritis_publication_title
        FROM publication_facts
        GROUP BY hcp_mdm_id, scoped_hcp_id, hcp_name
        HAVING COUNT(*) FILTER (WHERE is_lupus_nephritis) > 0
    ) ranked_facts
    ORDER BY
        ranked_facts.lupus_nephritis_publications DESC,
        ranked_facts.latest_lupus_nephritis_publication_date DESC NULLS LAST,
        ranked_facts.hcp_name NULLS LAST
    LIMIT :limit
) ranked
JOIN scoped_hcps scoped_hcp
    ON scoped_hcp.hcp_mdm_id = ranked.hcp_mdm_id
   AND scoped_hcp.scoped_hcp_id = ranked.scoped_hcp_id
"""
    + _PUBLICATION_PRIMARY_SITE_JOIN
    + """
ORDER BY
    ranked.lupus_nephritis_publications DESC,
    ranked.latest_lupus_nephritis_publication_date DESC NULLS LAST,
    scoped_hcp.hcp_name NULLS LAST
"""
)

_TOP_LUPUS_NEPHRITIS_PUBLICATION_HCPS_SQL = (
    _SCOPED_PUBLICATIONS_CTE + _TOP_LUPUS_NEPHRITIS_PUBLICATION_HCPS_SELECT
)


def get_top_lupus_nephritis_publication_hcps(
    user_id: str,
    limit: int = 10,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> list[dict]:
    """Top persona-scoped HCPs by lupus nephritis publication count."""
    return _execute_publication_query(
        _TOP_LUPUS_NEPHRITIS_PUBLICATION_HCPS_SQL,
        user_id,
        limit,
        tenant_id,
        persona,
        "get_top_lupus_nephritis_publication_hcps",
        proactive_scope=proactive_scope,
    )


_RECENT_LUPUS_NEPHRITIS_PUBLICATIONS_SELECT = (
    """
SELECT
    scoped_hcp.hcp_name,
    scoped_hcp.primary_phyn_spcl_desc,
    primary_site.site_name,
    primary_site.site_city,
    primary_site.site_state,
    ranked.publication_id_external AS pmid,
    ranked.publication_title,
    ranked.journal_name,
    TO_CHAR(ranked.publication_date, 'YYYY-MM-DD') AS publication_date,
    ranked.pub_url,
    ranked.is_clinical_trial,
    ranked.nct_id,
    ranked.trial_sponsor,
    ranked.trial_phase,
    ranked.total_coauthors
FROM (
    SELECT publication_facts.*
    FROM publication_facts
    WHERE publication_facts.is_lupus_nephritis
    ORDER BY
        publication_facts.publication_date DESC,
        publication_facts.hcp_name NULLS LAST,
        publication_facts.publication_id_external
    LIMIT :limit
) ranked
JOIN scoped_hcps scoped_hcp
    ON scoped_hcp.hcp_mdm_id = ranked.hcp_mdm_id
   AND scoped_hcp.scoped_hcp_id = ranked.scoped_hcp_id
"""
    + _PUBLICATION_PRIMARY_SITE_JOIN
    + """
ORDER BY
    ranked.publication_date DESC,
    scoped_hcp.hcp_name NULLS LAST,
    ranked.publication_id_external
"""
)

_RECENT_LUPUS_NEPHRITIS_PUBLICATIONS_SQL = (
    _SCOPED_PUBLICATIONS_CTE + _RECENT_LUPUS_NEPHRITIS_PUBLICATIONS_SELECT
)

_PUBLICATION_STATIC_CONTEXT_SQL = (
    _SCOPED_PUBLICATIONS_CTE
    + """,
top_publication_hcps AS (
"""
    + _TOP_HCPS_BY_PUBLICATION_VOLUME_SELECT
    + """
),
top_ln_publication_hcps AS (
"""
    + _TOP_LUPUS_NEPHRITIS_PUBLICATION_HCPS_SELECT
    + """
),
recent_ln_publications AS (
"""
    + _RECENT_LUPUS_NEPHRITIS_PUBLICATIONS_SELECT
    + """
)
SELECT
    'top_hcps_by_publication_volume' AS section,
    hcp_name,
    primary_phyn_spcl_desc,
    site_name,
    site_city,
    site_state,
    total_publications,
    lupus_nephritis_publications,
    clinical_trial_publications,
    latest_publication_date,
    latest_publication_title,
    NULL::TEXT AS latest_lupus_nephritis_publication_date,
    NULL::TEXT AS latest_lupus_nephritis_publication_title,
    NULL::TEXT AS publication_date,
    NULL::TEXT AS publication_title,
    NULL::TEXT AS journal_name,
    NULL::TEXT AS pmid,
    NULL::TEXT AS pub_url,
    NULL::BOOLEAN AS is_clinical_trial,
    NULL::TEXT AS nct_id,
    NULL::TEXT AS trial_sponsor,
    NULL::TEXT AS trial_phase,
    NULL::INTEGER AS total_coauthors
FROM top_publication_hcps
UNION ALL
SELECT
    'top_lupus_nephritis_publication_hcps' AS section,
    hcp_name,
    primary_phyn_spcl_desc,
    site_name,
    site_city,
    site_state,
    total_publications,
    lupus_nephritis_publications,
    clinical_trial_publications,
    NULL::TEXT AS latest_publication_date,
    NULL::TEXT AS latest_publication_title,
    latest_lupus_nephritis_publication_date,
    latest_lupus_nephritis_publication_title,
    NULL::TEXT AS publication_date,
    NULL::TEXT AS publication_title,
    NULL::TEXT AS journal_name,
    NULL::TEXT AS pmid,
    NULL::TEXT AS pub_url,
    NULL::BOOLEAN AS is_clinical_trial,
    NULL::TEXT AS nct_id,
    NULL::TEXT AS trial_sponsor,
    NULL::TEXT AS trial_phase,
    NULL::INTEGER AS total_coauthors
FROM top_ln_publication_hcps
UNION ALL
SELECT
    'recent_lupus_nephritis_publications' AS section,
    hcp_name,
    primary_phyn_spcl_desc,
    site_name,
    site_city,
    site_state,
    NULL::BIGINT AS total_publications,
    NULL::BIGINT AS lupus_nephritis_publications,
    NULL::BIGINT AS clinical_trial_publications,
    NULL::TEXT AS latest_publication_date,
    NULL::TEXT AS latest_publication_title,
    NULL::TEXT AS latest_lupus_nephritis_publication_date,
    NULL::TEXT AS latest_lupus_nephritis_publication_title,
    publication_date,
    publication_title,
    journal_name,
    pmid,
    pub_url,
    is_clinical_trial,
    nct_id,
    trial_sponsor,
    trial_phase,
    total_coauthors
FROM recent_ln_publications
"""
)


_PUBLICATIONS_DATASET_PREVIEW_SQL = (
    """
WITH scoped_hcps AS (
    SELECT DISTINCT ON (hcp_mdm_id)
        scoped_hcp_id,
        source_hcp_id,
        hcp_mdm_id,
        hcp_name,
        primary_phyn_spcl_desc
    FROM (
        SELECT
            h.hcp_id AS scoped_hcp_id,
            NULLIF(h.source_hcp_id, '') AS source_hcp_id,
            COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT) AS hcp_mdm_id,
            h.full_name AS hcp_name,
            h.primary_specialty AS primary_phyn_spcl_desc
        FROM public.hcp h
        LEFT JOIN public.personas hcp_persona
            ON hcp_persona.id = h.persona_id
           AND hcp_persona.tenant_id = h.tenant_id
        WHERE h.tenant_id = :tenant_id
          AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :row_persona
          AND (:tenant_wide_access OR h.ecosystem_name = ANY(:eco_names))
          AND """
    + _HCP_USER_ALIGNMENT_FILTER
    + r"""
    ) scoped
    ORDER BY hcp_mdm_id, hcp_name NULLS LAST, scoped_hcp_id
),
limited_publications AS (
    SELECT
        scoped_hcp.hcp_mdm_id AS hcp_id,
        scoped_hcp.scoped_hcp_id,
        scoped_hcp.hcp_name,
        scoped_hcp.primary_phyn_spcl_desc AS hcp_specialty,
        p.publication_id_external AS pmid,
        p.publication_title AS title,
        pa.abstract,
        pa.authors::TEXT AS authors,
        pa.mesh_terms::TEXT AS mesh_terms,
        p.journal_name AS journal,
        p.publication_date AS pub_date,
        p.pub_url,
        p.is_verified_by_hcp,
        'LUPUS_NEPHRITIS' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_lupus_nephritis,
        'IMMUNOLOGY' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_immunology,
        'RHEUMATOLOGY' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_rheumatology,
        'NEPHROLOGY' = ANY(
            regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
        ) AS is_nephrology,
        COALESCE(p.is_clinical_trial, FALSE) AS is_clinical_trial,
        p.nct_id,
        p.trial_sponsor,
        p.trial_phase,
        p.trial_url,
        p.total_coauthors
    FROM public.hcp_publication p
    JOIN public.hcp publication_hcp
        ON publication_hcp.hcp_id = p.hcp_id
       AND publication_hcp.tenant_id = p.tenant_id
    JOIN scoped_hcps scoped_hcp
        ON (
           (
               scoped_hcp.source_hcp_id IS NOT NULL
               AND publication_hcp.source_hcp_id = scoped_hcp.source_hcp_id
           )
           OR (
               scoped_hcp.source_hcp_id IS NULL
               AND publication_hcp.hcp_id = scoped_hcp.scoped_hcp_id
           )
       )
    LEFT JOIN public.pubmed_articles pa
        ON pa.pmid = p.publication_id_external
    WHERE p.tenant_id = :tenant_id
      AND p.publication_date IS NOT NULL
      AND p.publication_date <= CURRENT_DATE
      AND 'LUPUS_NEPHRITIS' = ANY(
          regexp_split_to_array(BTRIM(COALESCE(UPPER(p.topic), '')), '\s*,\s*')
      )
      AND NOT EXISTS (
          SELECT 1
          FROM public.hcp publication_hcp_newer
          JOIN public.hcp_publication newer
              ON newer.hcp_id = publication_hcp_newer.hcp_id
             AND newer.tenant_id = publication_hcp_newer.tenant_id
          WHERE publication_hcp_newer.tenant_id = :tenant_id
            AND (
               (
                   scoped_hcp.source_hcp_id IS NOT NULL
                   AND publication_hcp_newer.source_hcp_id = scoped_hcp.source_hcp_id
               )
               OR (
                   scoped_hcp.source_hcp_id IS NULL
                   AND publication_hcp_newer.hcp_id = scoped_hcp.scoped_hcp_id
               )
            )
            AND newer.publication_date IS NOT NULL
            AND newer.publication_date <= CURRENT_DATE
            AND COALESCE(newer.publication_id_external, newer.hcp_publication_id::TEXT)
                = COALESCE(p.publication_id_external, p.hcp_publication_id::TEXT)
            AND (
                newer.publication_date > p.publication_date
                OR (
                    newer.publication_date = p.publication_date
                    AND newer.hcp_publication_id < p.hcp_publication_id
                )
            )
      )
    ORDER BY p.publication_date DESC, scoped_hcp.hcp_name NULLS LAST, p.publication_id_external
    LIMIT :limit
)
SELECT
    limited.hcp_id,
    limited.hcp_name,
    primary_site.site_name AS hcp_site,
    limited.hcp_specialty,
    limited.pmid,
    limited.title,
    LEFT(COALESCE(limited.abstract, ''), 300) AS abstract,
    limited.authors,
    limited.mesh_terms,
    limited.journal,
    limited.pub_date,
    limited.pub_url,
    limited.is_verified_by_hcp,
    limited.is_lupus_nephritis,
    limited.is_immunology,
    limited.is_rheumatology,
    limited.is_nephrology,
    limited.is_clinical_trial,
    limited.nct_id,
    limited.trial_sponsor,
    limited.trial_phase,
    limited.trial_url,
    limited.total_coauthors,
    NULL::INTEGER AS matched_collaborators_count,
    NULL::TEXT AS matched_collaborator_names,
    NULL::TEXT AS matched_collaborator_ids,
    NULL::TEXT AS all_collaborators_with_affiliations
FROM limited_publications limited
LEFT JOIN LATERAL (
    SELECT s.site_name
    FROM public.hcp_affiliation af
    JOIN public.site s
        ON s.site_id = af.site_id
       AND s.tenant_id = af.tenant_id
    WHERE af.hcp_id = limited.scoped_hcp_id
      AND af.tenant_id = :tenant_id
      AND af.is_primary IS TRUE
    ORDER BY s.site_name NULLS LAST
    LIMIT 1
) primary_site ON TRUE
ORDER BY
    limited.pub_date DESC,
    limited.hcp_name NULLS LAST,
    limited.pmid
"""
)


def get_recent_lupus_nephritis_publications(
    user_id: str,
    limit: int = 10,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> list[dict]:
    """Most recent persona-scoped lupus nephritis publication records."""
    return _execute_publication_query(
        _RECENT_LUPUS_NEPHRITIS_PUBLICATIONS_SQL,
        user_id,
        limit,
        tenant_id,
        persona,
        "get_recent_lupus_nephritis_publications",
        proactive_scope=proactive_scope,
    )


def get_publications_dataset_preview(
    user_id: str,
    limit: int = 5,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    """Small publication preview for dataset_info without full context rollups."""
    rows = _execute_publication_query(
        _PUBLICATIONS_DATASET_PREVIEW_SQL,
        user_id,
        limit,
        tenant_id,
        persona,
        "get_publications_dataset_preview",
    )
    return pd.DataFrame(rows, columns=list(PUBLICATIONS_DATAFRAME_COLUMNS))


def get_publication_static_context_sections(
    user_id: str,
    limit: int = 10,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    proactive_scope: bool = False,
) -> dict[str, list[dict]]:
    """Return all publication static-context sections from one scoped DB query."""
    section_names = (
        "top_hcps_by_publication_volume",
        "top_lupus_nephritis_publication_hcps",
        "recent_lupus_nephritis_publications",
    )
    sections: dict[str, list[dict]] = {name: [] for name in section_names}
    rows = _execute_publication_query(
        _PUBLICATION_STATIC_CONTEXT_SQL,
        user_id,
        limit,
        tenant_id,
        persona,
        "get_publication_static_context_sections",
        proactive_scope=proactive_scope,
    )
    for row in rows:
        section = row.pop("section", None)
        if section in sections:
            sections[section].append(row)
    return sections


_SCOPED_PUBLICATION_PMIDS_SQL = (
    _SCOPED_PUBLICATIONS_CTE
    + """
SELECT DISTINCT publication_id_external AS pmid
FROM publication_facts
WHERE publication_id_external IS NOT NULL
  AND publication_id_external != ''
"""
)


def get_scoped_publication_pmids(
    user_id: str,
    limit: int = 500,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
) -> list[str]:
    """PMIDs visible to this user's persona scope — used to gate OpenSearch publication search.

    TAM: scoped to territory ecosystem.
    MSL: scoped to MSL ecosystem.
    TLL: tenant-wide (no ecosystem restriction).
    Returns empty list when scope cannot be resolved (prevents unscoped search).
    """
    rows = _execute_publication_query(
        _SCOPED_PUBLICATION_PMIDS_SQL,
        user_id,
        limit,
        tenant_id,
        persona,
        "get_scoped_publication_pmids",
    )
    return [r["pmid"] for r in rows if r.get("pmid")]


# ---------------------------------------------------------------------------
# Search Publication query.
# ---------------------------------------------------------------------------

_PMIDS_FOR_HCP_IDS_SQL = """
SELECT DISTINCT p.publication_id_external AS pmid
FROM public.hcp_publication p
JOIN public.hcp h ON h.hcp_id = p.hcp_id AND h.tenant_id = p.tenant_id
WHERE p.tenant_id = :tenant_id
  AND p.publication_id_external IS NOT NULL
  AND p.publication_id_external != ''
  AND (
    h.source_hcp_id = ANY(:hcp_mdm_ids)
    OR h.hcp_id::text = ANY(:hcp_mdm_ids)
  )
LIMIT 2000
"""


def get_pmids_for_hcp_ids(
    hcp_mdm_ids: list[str],
    tenant_id: str,
) -> list[str]:
    """Return PMIDs for a specific set of HCP MDM IDs, with no territory/persona gating.

    Matches against both ``source_hcp_id`` and the internal ``hcp_id::text`` so
    callers can pass either form.  Safe default: returns ``[]`` on DB error.
    """
    if not hcp_mdm_ids or not tenant_id:
        return []
    try:
        from sqlalchemy import text

        tenant_uuid = get_tenant_id_by_name(_resolve_tenant_name(tenant_id))
        if not tenant_uuid:
            return []
        session = _open_session()
        try:
            result = session.execute(
                text(_PMIDS_FOR_HCP_IDS_SQL),
                {"tenant_id": tenant_uuid, "hcp_mdm_ids": hcp_mdm_ids},
            )
            return [r["pmid"] for r in _rows_as_dicts(result) if r.get("pmid")]
        finally:
            session.close()
    except Exception as exc:
        logger.error("get_pmids_for_hcp_ids failed tenant_id=%s err=%s", tenant_id, exc)
        return []


def get_pmids_for_hcp_names(
    hcp_names: list[str],
    tenant_id: str,
) -> list[str]:
    """Return PMIDs for HCPs whose ``full_name`` fuzzy-matches any of the provided names.

    Uses pg_trgm similarity on ``full_name`` (GIN-indexed via ``ix_hcp_full_name_trgm``)
    so typos and missing middle names are tolerated without a separate fallback step.
    No territory or persona scoping — any HCP in the tenant can match.
    Safe default: returns ``[]`` on DB error.
    """
    if not hcp_names or not tenant_id:
        return []
    try:
        from sqlalchemy import text

        from libs.database.fuzzy_search import TRGM_SIMILARITY_THRESHOLD

        tenant_uuid = get_tenant_id_by_name(_resolve_tenant_name(tenant_id))
        if not tenant_uuid:
            return []

        # Build a numbered per-name fuzzy condition so each name is matched
        # independently. Joining all names into one string would create a
        # spurious combined query that matches no real HCP.
        names = [n.strip() for n in hcp_names if n.strip()]
        if not names:
            return []
        clauses: list[str] = []
        params: dict = {
            "tenant_id": tenant_uuid,
            "threshold": TRGM_SIMILARITY_THRESHOLD,
        }
        for i, name in enumerate(names):
            q = name.lower()
            clauses.append(f"similarity(lower(h.full_name), :q{i}) >= :threshold")
            params[f"q{i}"] = q

        where = "(" + " OR ".join(clauses) + ")"
        sql = f"""
SELECT DISTINCT p.publication_id_external AS pmid
FROM public.hcp_publication p
JOIN public.hcp h ON h.hcp_id = p.hcp_id AND h.tenant_id = p.tenant_id
WHERE p.tenant_id = :tenant_id
  AND p.publication_id_external IS NOT NULL
  AND p.publication_id_external != ''
  AND {where}
LIMIT 1000
"""
        session = _open_session()
        try:
            result = session.execute(text(sql), params)
            return [r["pmid"] for r in _rows_as_dicts(result) if r.get("pmid")]
        finally:
            session.close()
    except Exception as exc:
        logger.error(
            "get_pmids_for_hcp_names failed tenant_id=%s err=%s", tenant_id, exc
        )
        return []


# ---------------------------------------------------------------------------
# NBA alerts
# ---------------------------------------------------------------------------


_RECENT_NBA_HCP_SQL = """
SELECT
    h.source_hcp_id AS hcp_mdm_id,
    h.full_name AS hcp_name,
    h.city AS hcp_city,
    h.state AS hcp_state,
    n.action_taken,
    TO_CHAR(n.published_date, 'YYYY-MM-DD') AS published_date,
    n.channel,
    n.dismissed_reasons,
    n.alert_program_name,
    COALESCE(n.source_product_name, pr.brand_name) AS product_brand_name,
    n.reason_text
FROM public.hcp_nba_alerts n
JOIN public.hcp h ON h.hcp_id = n.hcp_id
LEFT JOIN public.personas hcp_persona
    ON hcp_persona.id = h.persona_id
   AND hcp_persona.tenant_id = h.tenant_id
LEFT JOIN public.users alert_user ON alert_user.id = n.user_id
LEFT JOIN public.product pr ON pr.product_id = n.product_id
WHERE n.tenant_id = :tenant_id
  AND n.hcp_id IS NOT NULL
  AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = 'tam'
  AND COALESCE(n.source_persona_id, alert_user.provider_user_id) = :user_id
  AND n.published_date >= CURRENT_DATE - make_interval(days => :days)
ORDER BY n.published_date DESC NULLS LAST
"""


_RECENT_NBA_SITE_SQL = """
SELECT
    s.source_site_id AS site_mdm_id,
    s.site_name,
    s.city AS site_city,
    s.state AS site_state,
    n.action_taken,
    TO_CHAR(n.published_date, 'YYYY-MM-DD') AS published_date,
    n.channel,
    n.dismissed_reasons,
    n.alert_program_name,
    COALESCE(n.source_product_name, pr.brand_name) AS product_brand_name,
    n.reason_text
FROM public.hcp_nba_alerts n
JOIN public.site s ON s.site_id = n.site_id
LEFT JOIN public.personas site_persona
    ON site_persona.id = s.persona_id
   AND site_persona.tenant_id = s.tenant_id
LEFT JOIN public.users alert_user ON alert_user.id = n.user_id
LEFT JOIN public.product pr ON pr.product_id = n.product_id
WHERE n.tenant_id = :tenant_id
  AND n.site_id IS NOT NULL
  AND COALESCE(LOWER(site_persona.persona_code), 'tam') = 'tam'
  AND COALESCE(n.source_persona_id, alert_user.provider_user_id) = :user_id
  AND n.published_date >= CURRENT_DATE - make_interval(days => :days)
ORDER BY n.published_date DESC NULLS LAST
"""


def get_recent_nba_alerts(
    user_id: str,
    days: int = 7,
    level: Literal["hcp", "site"] = "hcp",
    tenant_id: Optional[str] = None,
) -> list[dict]:
    """Recent NBA alerts for this TAM at either HCP or site level, already joined."""
    from sqlalchemy import text

    if level not in ("hcp", "site"):
        logger.error("get_recent_nba_alerts invalid level=%s", level)
        return []

    session = _open_session()
    try:
        tenant_uuid = get_tenant_id_by_name(_resolve_tenant_name(tenant_id))
        if not tenant_uuid:
            return []
        sql = _RECENT_NBA_HCP_SQL if level == "hcp" else _RECENT_NBA_SITE_SQL
        result = session.execute(
            text(sql),
            {"tenant_id": tenant_uuid, "user_id": user_id, "days": int(days)},
        )
        return _rows_as_dicts(result)
    except Exception as exc:
        logger.error(
            "get_recent_nba_alerts failed user_id=%s level=%s err=%s",
            user_id,
            level,
            exc,
        )
        return []
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Sales (`public.site_metrics`)
# ---------------------------------------------------------------------------


def get_territory_latest_snapshot_month(
    user_id: str,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
) -> Optional[str]:
    """Most recent YYYYMM string with sales data for the persona scope."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope = _get_sales_query_scope(session, user_id, tenant_id, persona)
        if scope is None:
            return None
        result = session.execute(
            text(
                f"""
                SELECT TO_CHAR(MAX(sm.snapshot_month), 'YYYYMM') AS latest_month
                FROM public.site_metrics sm
                JOIN public.site s ON s.site_id = sm.site_id
                LEFT JOIN public.personas site_persona
                    ON site_persona.id = s.persona_id
                   AND site_persona.tenant_id = s.tenant_id
                WHERE sm.tenant_id = :tenant_id
                  AND s.tenant_id = :tenant_id
                  AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
                  AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
                  AND {_SITE_ROW_PERSONA_FILTER}
                  AND sm.metric_name IS NULL
                """
            ),
            _scope_params(scope),
        )
        value = result.scalar()
        return str(value) if value else None
    except Exception as exc:
        logger.error(
            "get_territory_latest_snapshot_month failed user_id=%s err=%s",
            user_id,
            exc,
        )
        return None
    finally:
        session.close()


def _yyyymm_to_date(snapshot_month: str) -> str:
    snapshot_month = str(snapshot_month)
    return f"{snapshot_month[:4]}-{snapshot_month[4:6]}-01"


def get_product_site_volume(
    user_id: str,
    snapshot_month: str,
    brand: str,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
) -> dict:
    """Return `{sites: int, volume: int}` for a brand in a given YYYYMM month."""
    from sqlalchemy import text

    brand_norm = _normalize_brand(brand)
    session = _open_session()
    try:
        scope = _get_sales_query_scope(session, user_id, tenant_id, persona)
        if scope is None or not snapshot_month:
            return {"sites": 0, "volume": 0}
        result = session.execute(
            text(
                f"""
                SELECT
                    COUNT(DISTINCT sm.site_id) AS sites,
                    COALESCE(SUM(sm.product_qty), 0) AS volume
                FROM public.site_metrics sm
                JOIN public.site s ON s.site_id = sm.site_id
                LEFT JOIN public.personas site_persona
                    ON site_persona.id = s.persona_id
                   AND site_persona.tenant_id = s.tenant_id
                JOIN public.product pr ON pr.product_id = sm.product_id
                WHERE sm.tenant_id = :tenant_id
                  AND s.tenant_id = :tenant_id
                  AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
                  AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
                  AND {_SITE_ROW_PERSONA_FILTER}
                  AND sm.metric_name IS NULL
                  AND sm.snapshot_month = CAST(:snapshot_month AS DATE)
                  AND UPPER(pr.brand_name) = :brand
                """
            ),
            _scope_params(
                scope,
                snapshot_month=_yyyymm_to_date(snapshot_month),
                brand=brand_norm,
            ),
        )
        row = result.first()
        if row is None:
            return {"sites": 0, "volume": 0}
        return {
            "sites": int(_scalar_or_default(row[0], 0) or 0),
            "volume": int(_scalar_or_default(row[1], 0) or 0),
        }
    except Exception as exc:
        logger.error(
            "get_product_site_volume failed user_id=%s brand=%s err=%s",
            user_id,
            brand,
            exc,
        )
        return {"sites": 0, "volume": 0}
    finally:
        session.close()


def get_top_sites_for_product(
    user_id: str,
    snapshot_month: str,
    brand: str,
    limit: int = 5,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
) -> list[dict]:
    """Top sites by volume for one brand in one month. Pre-joined with site name/city/state."""
    from sqlalchemy import text

    brand_norm = _normalize_brand(brand)
    session = _open_session()
    try:
        scope = _get_sales_query_scope(session, user_id, tenant_id, persona)
        if scope is None or not snapshot_month:
            return []
        result = session.execute(
            text(
                f"""
                SELECT
                    s.source_site_id AS site_mdm_id,
                    s.site_name,
                    s.city AS site_city,
                    s.state AS site_state,
                    SUM(sm.product_qty) AS volume
                FROM public.site_metrics sm
                JOIN public.site s ON s.site_id = sm.site_id
                LEFT JOIN public.personas site_persona
                    ON site_persona.id = s.persona_id
                   AND site_persona.tenant_id = s.tenant_id
                JOIN public.product pr ON pr.product_id = sm.product_id
                WHERE sm.tenant_id = :tenant_id
                  AND s.tenant_id = :tenant_id
                  AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
                  AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
                  AND {_SITE_ROW_PERSONA_FILTER}
                  AND sm.metric_name IS NULL
                  AND sm.snapshot_month = CAST(:snapshot_month AS DATE)
                  AND UPPER(pr.brand_name) = :brand
                GROUP BY s.source_site_id, s.site_name, s.city, s.state
                HAVING SUM(sm.product_qty) > 0
                ORDER BY volume DESC NULLS LAST
                LIMIT :limit
                """
            ),
            _scope_params(
                scope,
                snapshot_month=_yyyymm_to_date(snapshot_month),
                brand=brand_norm,
                limit=int(limit),
            ),
        )
        return _rows_as_dicts(result)
    except Exception as exc:
        logger.error(
            "get_top_sites_for_product failed user_id=%s brand=%s err=%s",
            user_id,
            brand,
            exc,
        )
        return []
    finally:
        session.close()


def get_product_totals_for_month(
    user_id: str,
    snapshot_month: str,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
) -> list[dict]:
    """All products for a month: `[{brand, sites, volume}, ...]`, sorted by volume desc."""
    from sqlalchemy import text

    session = _open_session()
    try:
        scope = _get_sales_query_scope(session, user_id, tenant_id, persona)
        if scope is None or not snapshot_month:
            return []
        result = session.execute(
            text(
                f"""
                SELECT
                    pr.brand_name AS brand,
                    COUNT(DISTINCT sm.site_id) AS sites,
                    COALESCE(SUM(sm.product_qty), 0) AS volume
                FROM public.site_metrics sm
                JOIN public.site s ON s.site_id = sm.site_id
                LEFT JOIN public.personas site_persona
                    ON site_persona.id = s.persona_id
                   AND site_persona.tenant_id = s.tenant_id
                JOIN public.product pr ON pr.product_id = sm.product_id
                WHERE sm.tenant_id = :tenant_id
                  AND s.tenant_id = :tenant_id
                  AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
                  AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
                  AND {_SITE_ROW_PERSONA_FILTER}
                  AND sm.metric_name IS NULL
                  AND sm.snapshot_month = CAST(:snapshot_month AS DATE)
                GROUP BY pr.brand_name
                ORDER BY volume DESC NULLS LAST
                """
            ),
            _scope_params(scope, snapshot_month=_yyyymm_to_date(snapshot_month)),
        )
        return [
            {
                "brand": row._mapping["brand"],
                "sites": int(_scalar_or_default(row._mapping["sites"], 0) or 0),
                "volume": int(_scalar_or_default(row._mapping["volume"], 0) or 0),
            }
            for row in result
        ]
    except Exception as exc:
        logger.error(
            "get_product_totals_for_month failed user_id=%s err=%s", user_id, exc
        )
        return []
    finally:
        session.close()


def get_site_count_for_products(
    user_id: str,
    snapshot_month: str,
    brands: Iterable[str],
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
) -> int:
    """Distinct-site count across a set of brands in one YYYYMM month."""
    from sqlalchemy import text

    brand_list = _normalize_brands(brands)
    if not brand_list:
        return 0

    session = _open_session()
    try:
        scope = _get_sales_query_scope(session, user_id, tenant_id, persona)
        if scope is None or not snapshot_month:
            return 0
        result = session.execute(
            text(
                f"""
                SELECT COUNT(DISTINCT sm.site_id) AS sites
                FROM public.site_metrics sm
                JOIN public.site s ON s.site_id = sm.site_id
                LEFT JOIN public.personas site_persona
                    ON site_persona.id = s.persona_id
                   AND site_persona.tenant_id = s.tenant_id
                JOIN public.product pr ON pr.product_id = sm.product_id
                WHERE sm.tenant_id = :tenant_id
                  AND s.tenant_id = :tenant_id
                  AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
                  AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
                  AND {_SITE_ROW_PERSONA_FILTER}
                  AND sm.metric_name IS NULL
                  AND sm.snapshot_month = CAST(:snapshot_month AS DATE)
                  AND UPPER(pr.brand_name) = ANY(:brands)
                """
            ),
            _scope_params(
                scope,
                snapshot_month=_yyyymm_to_date(snapshot_month),
                brands=brand_list,
            ),
        )
        return int(result.scalar() or 0)
    except Exception as exc:
        logger.error(
            "get_site_count_for_products failed user_id=%s err=%s", user_id, exc
        )
        return 0
    finally:
        session.close()


def get_sales_static_context_snapshot(
    user_id: str,
    *,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    gazyva_brand: str = "GAZYVA",
    advanced_therapy_brands: Iterable[str] = (),
    top_sites_limit: int = 5,
) -> dict:
    """Return all sales static-context inputs from one scoped DB query."""
    from sqlalchemy import text

    adv_brands = _normalize_brands(advanced_therapy_brands)
    session = _open_session()
    try:
        scope = _get_sales_query_scope(session, user_id, tenant_id, persona)
        if scope is None:
            return {}
        result = session.execute(
            text(
                f"""
                WITH global_latest AS (
                    SELECT MAX(sm.snapshot_month) AS latest_month
                    FROM public.site_metrics sm
                    WHERE sm.tenant_id = :tenant_id
                      AND sm.metric_name IS NULL
                ),
                global_latest_sales AS (
                    SELECT
                        sm.site_id,
                        sm.product_qty,
                        sm.snapshot_month,
                        pr.brand_name,
                        UPPER(pr.brand_name) AS brand_key,
                        s.source_site_id,
                        s.site_name,
                        s.city AS site_city,
                        s.state AS site_state
                    FROM public.site_metrics sm
                    JOIN public.site s ON s.site_id = sm.site_id
                    LEFT JOIN public.personas site_persona
                        ON site_persona.id = s.persona_id
                       AND site_persona.tenant_id = s.tenant_id
                    JOIN public.product pr ON pr.product_id = sm.product_id
                    WHERE sm.tenant_id = :tenant_id
                      AND s.tenant_id = :tenant_id
                      AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
                      AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
                      AND {_SITE_ROW_PERSONA_FILTER}
                      AND sm.metric_name IS NULL
                      AND sm.snapshot_month = (SELECT latest_month FROM global_latest)
                ),
                fallback_latest AS (
                    SELECT MAX(sm.snapshot_month) AS latest_month
                    FROM public.site_metrics sm
                    JOIN public.site s ON s.site_id = sm.site_id
                    LEFT JOIN public.personas site_persona
                        ON site_persona.id = s.persona_id
                       AND site_persona.tenant_id = s.tenant_id
                    WHERE NOT EXISTS (SELECT 1 FROM global_latest_sales)
                      AND sm.tenant_id = :tenant_id
                      AND s.tenant_id = :tenant_id
                      AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
                      AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
                      AND {_SITE_ROW_PERSONA_FILTER}
                      AND sm.metric_name IS NULL
                ),
                latest AS (
                    SELECT latest_month
                    FROM global_latest
                    WHERE EXISTS (SELECT 1 FROM global_latest_sales)
                    UNION ALL
                    SELECT latest_month
                    FROM fallback_latest
                    WHERE NOT EXISTS (SELECT 1 FROM global_latest_sales)
                ),
                latest_sales AS (
                    SELECT * FROM global_latest_sales
                    UNION ALL
                    SELECT
                        sm.site_id,
                        sm.product_qty,
                        sm.snapshot_month,
                        pr.brand_name,
                        UPPER(pr.brand_name) AS brand_key,
                        s.source_site_id,
                        s.site_name,
                        s.city AS site_city,
                        s.state AS site_state
                    FROM public.site_metrics sm
                    JOIN public.site s ON s.site_id = sm.site_id
                    LEFT JOIN public.personas site_persona
                        ON site_persona.id = s.persona_id
                       AND site_persona.tenant_id = s.tenant_id
                    JOIN public.product pr ON pr.product_id = sm.product_id
                    WHERE NOT EXISTS (SELECT 1 FROM global_latest_sales)
                      AND sm.tenant_id = :tenant_id
                      AND s.tenant_id = :tenant_id
                      AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
                      AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
                      AND {_SITE_ROW_PERSONA_FILTER}
                      AND sm.metric_name IS NULL
                      AND sm.snapshot_month = (SELECT latest_month FROM fallback_latest)
                ),
                product_totals AS (
                    SELECT
                        brand_name AS brand,
                        COUNT(DISTINCT site_id) AS sites,
                        COALESCE(SUM(product_qty), 0) AS volume
                    FROM latest_sales
                    GROUP BY brand_name
                ),
                gazyva_totals AS (
                    SELECT
                        COUNT(DISTINCT site_id) AS sites,
                        COALESCE(SUM(product_qty), 0) AS volume
                    FROM latest_sales
                    WHERE brand_key = :gazyva_brand
                ),
                top_gazyva_sites AS (
                    SELECT
                        source_site_id AS site_mdm_id,
                        site_name,
                        site_city,
                        site_state,
                        COALESCE(SUM(product_qty), 0) AS volume
                    FROM latest_sales
                    WHERE brand_key = :gazyva_brand
                    GROUP BY source_site_id, site_name, site_city, site_state
                    HAVING COALESCE(SUM(product_qty), 0) > 0
                    ORDER BY volume DESC NULLS LAST
                    LIMIT :top_sites_limit
                )
                SELECT
                    TO_CHAR((SELECT latest_month FROM latest), 'YYYYMM') AS recent_month,
                    COALESCE(
                        (
                            SELECT jsonb_agg(
                                jsonb_build_object(
                                    'brand', brand,
                                    'sites', sites,
                                    'volume', volume
                                )
                                ORDER BY volume DESC NULLS LAST
                            )
                            FROM product_totals
                        ),
                        '[]'::jsonb
                    ) AS totals,
                    (SELECT COUNT(DISTINCT site_id) FROM latest_sales) AS total_sites,
                    (SELECT sites FROM gazyva_totals) AS gazyva_sites,
                    (SELECT volume FROM gazyva_totals) AS gazyva_volume,
                    COALESCE(
                        (
                            SELECT jsonb_agg(
                                jsonb_build_object(
                                    'site_mdm_id', site_mdm_id,
                                    'site_name', site_name,
                                    'site_city', site_city,
                                    'site_state', site_state,
                                    'volume', volume
                                )
                                ORDER BY volume DESC NULLS LAST
                            )
                            FROM top_gazyva_sites
                        ),
                        '[]'::jsonb
                    ) AS top_sites,
                    (
                        SELECT COUNT(DISTINCT site_id)
                        FROM latest_sales
                        WHERE brand_key = ANY(:advanced_therapy_brands)
                    ) AS advanced_therapy_sites
                """
            ),
            _scope_params(
                scope,
                gazyva_brand=_normalize_brand(gazyva_brand),
                advanced_therapy_brands=adv_brands,
                top_sites_limit=int(top_sites_limit),
            ),
        )
        row = result.first()
        if row is None or not row._mapping.get("recent_month"):
            return {}
        mapping = row._mapping
        return {
            "recent_month": mapping.get("recent_month"),
            "totals": list(mapping.get("totals") or []),
            "total_sites": int(_scalar_or_default(mapping.get("total_sites"), 0) or 0),
            "gazyva_sites": int(
                _scalar_or_default(mapping.get("gazyva_sites"), 0) or 0
            ),
            "gazyva_volume": int(
                _scalar_or_default(mapping.get("gazyva_volume"), 0) or 0
            ),
            "top_sites": list(mapping.get("top_sites") or []),
            "advanced_therapy_sites": int(
                _scalar_or_default(mapping.get("advanced_therapy_sites"), 0) or 0
            ),
        }
    except Exception as exc:
        logger.error(
            "get_sales_static_context_snapshot failed user_id=%s err=%s",
            user_id,
            exc,
        )
        return {}
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Dataset preview (for dataset_info prompt scaffolding)
# ---------------------------------------------------------------------------


_DATASET_COLUMNS = {
    "dim_hcp": HCP_DATAFRAME_COLUMNS,
    "dim_site": SITE_DATAFRAME_COLUMNS,
    "dim_tam": TAM_DATAFRAME_COLUMNS,
    "fact_hcp_interactions": INTERACTIONS_DATAFRAME_COLUMNS,
    "fact_nba": NBA_DATAFRAME_COLUMNS,
    "fact_hcp_publications": PUBLICATIONS_DATAFRAME_COLUMNS,
    "fact_sales": SALES_DATAFRAME_COLUMNS,
}


_DATASET_GETTER_NAMES = {
    "dim_hcp": "get_hcp_dataframe",
    "dim_site": "get_site_dataframe",
    "dim_tam": "get_tam_dataframe",
    "fact_hcp_interactions": "get_interactions_dataframe",
    "fact_nba": "get_nba_dataframe",
    "fact_hcp_publications": "get_publications_dataframe",
    "fact_sales": "get_sales_dataframe",
}


def _get_sales_dataset_preview(
    user_id: str,
    limit: int,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    from sqlalchemy import text

    session = _open_session()
    try:
        scope = _get_sales_query_scope(session, user_id, tenant_id, persona)
        if scope is None:
            return pd.DataFrame()
        result = session.execute(
            text(
                f"""
                SELECT
                    s.source_site_id AS site_mdm_id,
                    pr.brand_name AS product_brand_name,
                    CAST(TO_CHAR(sm.snapshot_month, 'YYYYMM') AS INTEGER) AS date_year_month,
                    sm.product_qty,
                    sm.monthly_product_share,
                    sm.monthly_adv_therapy_share
                FROM public.site_metrics sm
                JOIN public.site s ON s.site_id = sm.site_id
                LEFT JOIN public.personas site_persona
                    ON site_persona.id = s.persona_id
                   AND site_persona.tenant_id = s.tenant_id
                JOIN public.product pr ON pr.product_id = sm.product_id
                WHERE sm.tenant_id = :tenant_id
                  AND s.tenant_id = :tenant_id
                  AND (:tenant_wide_access OR s.ecosystem_name = ANY(:eco_names))
                  AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
                  AND {_SITE_ROW_PERSONA_FILTER}
                  AND sm.metric_name IS NULL
                ORDER BY sm.snapshot_month DESC NULLS LAST, s.site_name NULLS LAST
                LIMIT :limit
                """
            ),
            _scope_params(scope, limit=int(limit)),
        )
        return pd.DataFrame(_rows_as_dicts(result))
    except Exception as exc:
        logger.error(
            "_get_sales_dataset_preview failed user_id=%s err=%s", user_id, exc
        )
        return pd.DataFrame()
    finally:
        session.close()


def _get_lightweight_dataset_preview(
    user_id: str,
    dataset: str,
    limit: int,
    tenant_id: Optional[str],
    persona: Optional[str],
) -> Optional[pd.DataFrame]:
    if dataset == "dim_tam":
        return pd.DataFrame(
            list_territory_ecosystems(user_id, tenant_id, persona)
        ).head(limit)
    if dataset == "dim_hcp":
        return pd.DataFrame(
            get_scoped_hcps_for_static_context(
                user_id, limit=limit, tenant_id=tenant_id, persona=persona
            )
        )
    if dataset == "dim_site":
        return pd.DataFrame(
            get_scoped_sites_for_static_context(
                user_id, limit=limit, tenant_id=tenant_id, persona=persona
            )
        )
    if dataset == "fact_hcp_publications":
        return get_publications_dataset_preview(
            user_id, limit=limit, tenant_id=tenant_id, persona=persona
        )
    if dataset == "fact_sales":
        return _get_sales_dataset_preview(user_id, limit, tenant_id, persona)
    return None


def get_dataset_preview(
    user_id: str,
    dataset: Literal[
        "dim_hcp",
        "dim_site",
        "dim_tam",
        "fact_hcp_interactions",
        "fact_nba",
        "fact_sales",
        "fact_hcp_publications",
    ],
    n: int = 5,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    """
    Return a small CSV-shaped preview (first `n` rows) of a dataset as a
    DataFrame. Used by `dataset_info` prompt scaffolding where the LLM still
    reasons in CSV-column names.

    Optional datasets return an empty DataFrame with their expected columns when
    the scoped user has no rows.
    """
    columns = _DATASET_COLUMNS.get(dataset)
    if columns is None:
        logger.error("get_dataset_preview unknown dataset=%s", dataset)
        return pd.DataFrame()

    try:
        limit = max(0, int(n))
        df = _get_lightweight_dataset_preview(
            user_id,
            dataset,
            limit,
            _resolve_tenant_name(tenant_id),
            persona,
        )
        if df is not None:
            return df.head(limit)

        getter_name = _DATASET_GETTER_NAMES.get(dataset)
        if getter_name is None:
            return pd.DataFrame(columns=list(columns))

        import sys

        module = sys.modules[__name__]
        getter = getattr(module, getter_name, None)
        if getter is None:
            logger.error("get_dataset_preview getter missing name=%s", getter_name)
            return pd.DataFrame(columns=list(columns))
        return getter(
            user_id,
            tenant_id=_resolve_tenant_name(tenant_id),
            limit=limit,
            persona=persona,
        )
    except Exception as exc:
        logger.error(
            "get_dataset_preview failed dataset=%s user_id=%s err=%s",
            dataset,
            user_id,
            exc,
        )
        return pd.DataFrame(columns=list(columns))


# ---------------------------------------------------------------------------
# TAM timezone helper
# ---------------------------------------------------------------------------


def get_first_ecosystem_name(
    user_id: str,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
) -> Optional[str]:
    """First non-null `ecosystem_name` from shared persona mappings."""
    from sqlalchemy import text

    session = _open_session()
    try:
        tenant_uuid = get_tenant_id_by_name(_resolve_tenant_name(tenant_id))
        if not tenant_uuid:
            return None
        persona_code = (persona or "tam").strip().lower()
        result = session.execute(
            text(
                """
                SELECT eco.ecosystem_name
                FROM public.users u
                JOIN public.persona_mapping pm
                    ON pm.tenant_id = u.tenant_id
                   AND pm.user_id = u.id
                JOIN public.personas p
                    ON p.id = pm.persona_id
                LEFT JOIN LATERAL unnest(
                    COALESCE(pm.assignment_start_date, ARRAY[]::DATE[]),
                    COALESCE(pm.ecosystem_name, ARRAY[]::VARCHAR[])
                ) AS eco(assignment_start_date, ecosystem_name) ON TRUE
                WHERE u.tenant_id = :tenant_id
                  AND u.provider_user_id = :user_id
                  AND LOWER(p.persona_code) = :persona
                  AND eco.ecosystem_name IS NOT NULL
                ORDER BY eco.assignment_start_date ASC NULLS LAST
                LIMIT 1
                """
            ),
            {"tenant_id": tenant_uuid, "user_id": user_id, "persona": persona_code},
        )
        value = result.scalar()
        return str(value).strip() if value else None
    except Exception as exc:
        logger.error("get_first_ecosystem_name failed user_id=%s err=%s", user_id, exc)
        return None
    finally:
        session.close()


# ---------------------------------------------------------------------------
# hcp_directory.HCPService queries
# ---------------------------------------------------------------------------


def list_specialties_for_tam(
    user_id: str,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    territory_scope: Optional[str] = "region",
    raise_on_error: bool = False,
) -> list[str]:
    """Distinct primary specialties for HCPs in this selected field user's territory.

    By default DB errors are logged and produce an empty-list safe default;
    callers that want to distinguish "no data" from "DB error" should pass
    `raise_on_error=True`.
    """
    from sqlalchemy import text

    session = _open_session()
    try:
        scope = _get_directory_query_scope(
            session, user_id, tenant_id, persona, territory_scope
        )
        if scope is None:
            return []
        result = session.execute(
            text(
                f"""
            SELECT DISTINCT h.primary_specialty
            FROM public.hcp h
            LEFT JOIN public.personas hcp_persona
                ON hcp_persona.id = h.persona_id
               AND hcp_persona.tenant_id = h.tenant_id
            WHERE h.tenant_id = :tenant_id
              {"AND h.ecosystem_name = ANY(:eco_names)" if not scope.tenant_wide_access else ""}
              AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :persona
              AND {_HCP_USER_ALIGNMENT_FILTER}
              AND h.primary_specialty IS NOT NULL
              AND TRIM(h.primary_specialty) <> ''
            ORDER BY 1
                """
            ),
            _scope_params(scope, user_id=user_id),
        )
        return [row[0] for row in result if row[0]]
    except Exception as exc:
        logger.error("list_specialties_for_tam failed user_id=%s err=%s", user_id, exc)
        if raise_on_error:
            raise
        return []
    finally:
        session.close()


_HCP_LIST_SORT_MAP = {
    "hcp_name": "h.full_name",
    "hcp_first_name": "h.first_name",
    "hcp_last_name": "h.last_name",
    "primary_specialty": "h.primary_specialty",
    "site_name": "s.site_name",
    # MSL-only column; falls back to a default sort for personas without it.
    "publication_count": "COALESCE(hpc.publication_count, 0)",
}


def list_hcps_for_tam(
    user_id: str,
    page: int = 1,
    limit: Optional[int] = 20,
    search: Optional[str] = None,
    specialty: Optional[str] = None,
    sort_by: str = "hcp_name",
    sort_order: str = "asc",
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    territory_scope: Optional[str] = "region",
    raise_on_error: bool = False,
) -> tuple[list[dict], int]:
    """
    Paginated, filterable, sortable list of HCPs in this field user's territory.
    `last_interaction_date` is NOT joined here — the service adds it from
    `read_crm_all_latest_interaction_dates()` on the returned page.

    Pass `limit=None` to skip LIMIT/OFFSET entirely (used when the caller
    needs to sort/paginate in-process by a non-DB field like
    `last_interaction_date`).
    Pass `raise_on_error=True` so DB failures bubble up instead of being
    silently converted to `([], 0)`.

    Returns `(rows, total)`.
    """
    from sqlalchemy import text

    from libs.database.fuzzy_search import fuzzy_params, fuzzy_score, fuzzy_where

    session = _open_session()
    try:
        scope = _get_directory_query_scope(
            session, user_id, tenant_id, persona, territory_scope
        )
        if scope is None:
            return [], 0

        # Normalize at the boundary: whitespace-only search must behave like no
        # search. Left un-normalized, a blank query would build :substr='%%' /
        # :prefix='%' and match every row (today's latent whitespace bug).
        search = (search or "").strip() or None

        # Publication counts are an MSL-only metric; TAM never sees them.
        include_publications = scope.persona_code == "msl"
        sort_by_publication_count = (
            include_publications and sort_by == "publication_count"
        )
        defer_publication_counts = (
            include_publications and not sort_by_publication_count
        )

        sort_column = _HCP_LIST_SORT_MAP.get(sort_by, "h.full_name")
        if sort_by == "publication_count" and not include_publications:
            sort_column = "h.full_name"
        sort_direction = "ASC" if sort_order.lower() != "desc" else "DESC"

        params: dict[str, Any] = {
            "tenant_id": scope.tenant_uuid,
            "persona": scope.row_persona,
            "require_user_hcp_alignment": scope.require_user_hcp_alignment,
            "user_id": user_id,
        }
        if include_publications:
            params["row_persona"] = scope.row_persona
            params["tenant_wide_access"] = scope.tenant_wide_access
            params["eco_names"] = scope.eco_names
        from_sql = """
        FROM public.hcp h
        LEFT JOIN public.personas hcp_persona
            ON hcp_persona.id = h.persona_id
           AND hcp_persona.tenant_id = h.tenant_id
        LEFT JOIN public.hcp_affiliation af
            ON af.hcp_id = h.hcp_id AND af.is_primary IS TRUE
        LEFT JOIN public.site s ON s.site_id = af.site_id
        """
        directory_from_sql = from_sql
        if sort_by_publication_count:
            from_sql += """
        LEFT JOIN hcp_publication_counts hpc
            ON hpc.hcp_mdm_id = COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT)
        """
        where_clauses = [
            "h.tenant_id = :tenant_id",
        ]
        if not scope.tenant_wide_access:
            where_clauses.append("h.ecosystem_name = ANY(:eco_names)")
            params["eco_names"] = scope.eco_names
        where_clauses.append(
            """
            COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :persona
            """
        )
        if scope.require_user_hcp_alignment:
            where_clauses.append(_HCP_USER_ALIGNMENT_FILTER.strip())
        if specialty:
            params["specialty"] = specialty
            where_clauses.append("UPPER(h.primary_specialty) = UPPER(:specialty)")
        # Fuzzy relevance search (shared across tenants). full_name is the
        # trigram-indexed primary column; specialty / site_name / source_hcp_id
        # match by substring only. The same columns searched before, now typo-
        # tolerant and ranked. Gated on `search` so the no-search path is unchanged.
        hcp_search_cols = (
            "h.full_name",
            ["h.primary_specialty", "s.site_name", "h.source_hcp_id"],
        )
        if search:
            where_clauses.append(fuzzy_where(*hcp_search_cols))
            params.update(fuzzy_params(search))
        where_sql = " AND ".join(where_clauses)

        pagination_sql = ""
        if limit is not None:
            params["limit"] = int(limit)
            params["offset"] = max(0, (int(page) - 1) * int(limit))
            pagination_sql = " LIMIT :limit OFFSET :offset"

        if sort_by_publication_count:
            with_sql = _build_msl_hcp_list_publication_with_clause(
                directory_from_sql, where_sql
            )
            publication_select = (
                "COALESCE(hpc.publication_count, 0) AS publication_count,"
            )
        else:
            with_sql = ""
            publication_select = ""

        # When searching, rank by relevance first; the requested sort (incl. an
        # explicit MSL publication_count sort) becomes the tiebreak. Otherwise
        # keep the plain sort and emit no score column (byte-identical path).
        if search:
            score_expr = fuzzy_score(*hcp_search_cols)
            search_score_select = f"\n                {score_expr} AS _search_score,"
            order_by_sql = (
                f"_search_score DESC, {sort_column} {sort_direction} NULLS LAST"
            )
        else:
            search_score_select = ""
            order_by_sql = f"{sort_column} {sort_direction} NULLS LAST"

        sql = f"""
            {with_sql}
            SELECT
                COALESCE(NULLIF(h.source_hcp_id, ''), h.hcp_id::TEXT) AS hcp_mdm_id,
                h.full_name AS hcp_name,
                h.first_name AS hcp_first_name,
                h.last_name AS hcp_last_name,
                h.primary_specialty AS primary_phyn_spcl_desc,
                s.site_name,{search_score_select}
                {publication_select}
                COUNT(*) OVER () AS _total
            {from_sql}
            WHERE {where_sql}
            ORDER BY {order_by_sql}{pagination_sql}
        """

        result = session.execute(text(sql), params)
        rows = _rows_as_dicts(result)
        total = int(rows[0]["_total"]) if rows else 0
        for row in rows:
            row.pop("_total", None)
            row.pop("_search_score", None)
        if defer_publication_counts and rows:
            counts = _fetch_hcp_publication_counts_by_mdm_ids(
                session,
                scope,
                user_id,
                [row.get("hcp_mdm_id") for row in rows],
                raise_on_error=raise_on_error,
            )
            _attach_hcp_publication_counts(rows, counts)
        return rows, total
    except Exception as exc:
        logger.error("list_hcps_for_tam failed user_id=%s err=%s", user_id, exc)
        if raise_on_error:
            raise
        return [], 0
    finally:
        session.close()


_HCP_DETAIL_SQL = (
    """
WITH hcp_metric_pivot AS (
    SELECT
        hcp_id,
        MAX(CASE WHEN metric_name = 'TOTAL DIAGNOSED LN PATIENTS' THEN metric_value END) AS total_diagnosed_ln_patient_count,
        MAX(CASE WHEN metric_name = 'ADVANCED THERAPY LN PATIENTS' THEN metric_value END) AS advanced_therapy_for_ln_patients_count,
        MAX(CASE WHEN metric_name = 'STANDARD THERAPY LN PATIENTS' THEN metric_value END) AS standard_therapy_for_ln_patients_count,
        MAX(CASE WHEN metric_name = 'BENLYSTA SC' THEN metric_value END) AS benlysta_sc,
        MAX(CASE WHEN metric_name = 'BENLYSTA IV' THEN metric_value END) AS benlysta_iv,
        MAX(CASE WHEN metric_name = 'RTX OR BIOSIMILARS' THEN metric_value END) AS rtx_or_biosimilars,
        MAX(CASE WHEN metric_name = 'SAPHNELO' THEN metric_value END) AS saphnelo
    FROM public.hcp_metrics
    WHERE tenant_id = :tenant_id
      AND hcp_id IS NOT NULL
    GROUP BY hcp_id
),
"""
    + _SITE_STATIC_METRIC_PIVOT_CTE
    + """
SELECT
    h.source_hcp_id AS hcp_mdm_id,
    h.full_name AS hcp_name,
    h.first_name AS hcp_first_name,
    h.last_name AS hcp_last_name,
    h.primary_specialty AS primary_phyn_spcl_desc,
    h.secondary_specialty AS secondary_phyn_spcl_desc,
    h.npi_number AS hcp_npi_number,
    h.hcp_type,
    h.hcp_sub_type,
    h.gender AS hcp_gender,
    h.years_in_practice AS hcp_years_in_practice,
    h.address_line_1 AS hcp_address_1,
    h.address_line_2 AS hcp_address_2,
    h.city AS hcp_city,
    h.state AS hcp_state,
    h.postal_code AS hcp_zip,
    h.ecosystem_code AS hcp_ecosystem_code,
    h.ecosystem_name AS hcp_ecosystem_name,
    s.source_site_id AS site_mdm_id,
    s.site_name,
    s.address_line_1 AS site_address_1,
    s.city AS site_city,
    s.state AS site_state,
    s.postal_code AS site_zip,
    gsm.genentech_discount_program_eligible_flag,
    a.hcp_persona_segment AS hcp_personas,
    a.top_1_driver,
    a.top_2_driver,
    a.top_1_barrier,
    a.top_2_barrier,
    m.total_diagnosed_ln_patient_count,
    m.advanced_therapy_for_ln_patients_count,
    m.standard_therapy_for_ln_patients_count,
    m.benlysta_sc,
    m.benlysta_iv,
    m.rtx_or_biosimilars,
    m.saphnelo
FROM public.hcp h
LEFT JOIN public.personas hcp_persona
    ON hcp_persona.id = h.persona_id
   AND hcp_persona.tenant_id = h.tenant_id
LEFT JOIN public.hcp_affiliation af
    ON af.hcp_id = h.hcp_id AND af.is_primary IS TRUE
LEFT JOIN public.site s ON s.site_id = af.site_id
LEFT JOIN site_static_metric_pivot gsm ON gsm.site_id = s.site_id
LEFT JOIN public.field_hcp_alignment a
    ON a.hcp_id = h.hcp_id
   AND a.tenant_id = :tenant_id
   AND (
       a.territory_id = :user_id
       OR EXISTS (
           SELECT 1
           FROM public.users alignment_user
           WHERE alignment_user.id = a.user_id
             AND alignment_user.provider_user_id = :user_id
       )
   )
   AND COALESCE(a.is_current, TRUE)
LEFT JOIN hcp_metric_pivot m ON m.hcp_id = h.hcp_id
WHERE h.tenant_id = :tenant_id
  AND h.source_hcp_id = :hcp_mdm_id
  AND h.ecosystem_name = ANY(:eco_names)
  AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :persona
LIMIT 1
"""
)


def get_hcp_detail(
    user_id: str,
    hcp_mdm_id: Any,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    territory_scope: Optional[str] = "region",
    raise_on_error: bool = False,
) -> Optional[dict]:
    """Single HCP record joined with primary site + GDP flag + alignment + metrics.

    Territory scoping is enforced: the HCP's `ecosystem_name` must belong to
    the selected user's persona-scoped ecosystems. Returns `None` for HCPs
    outside the territory. Set `raise_on_error=True` to surface DB errors to
    callers.
    """
    from sqlalchemy import text

    session = _open_session()
    try:
        scope = _get_directory_query_scope(
            session, user_id, tenant_id, persona, territory_scope
        )
        if scope is None:
            return None
        sql_text = _apply_hcp_detail_scope_sql(_HCP_DETAIL_SQL, scope)
        result = session.execute(
            text(sql_text),
            {
                "tenant_id": scope.tenant_uuid,
                "user_id": user_id,
                "hcp_mdm_id": str(hcp_mdm_id),
                "eco_names": scope.eco_names,
                "persona": scope.row_persona,
                "require_user_hcp_alignment": scope.require_user_hcp_alignment,
            },
        )
        row = result.first()
        if row is None:
            return None
        return dict(row._mapping)
    except Exception as exc:
        logger.error(
            "get_hcp_detail failed user_id=%s hcp_mdm_id=%s err=%s",
            user_id,
            hcp_mdm_id,
            exc,
        )
        if raise_on_error:
            raise
        return None
    finally:
        session.close()


_SITE_LIST_SORT_MAP = {
    "site_name": "s.site_name",
    "site_city": "s.city",
    "site_state": "s.state",
    "site_type": "s.site_type",
    "account_priority": "s.account_priority",
    "corp_name": "c.site_name",
    # MSL-only column; falls back to a default sort for personas without it.
    "publication_count": "COALESCE(spc.publication_count, 0)",
}


def list_sites_for_tam(
    user_id: str,
    page: int = 1,
    limit: int = 20,
    search: Optional[str] = None,
    sort_by: str = "site_name",
    sort_order: str = "asc",
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    territory_scope: Optional[str] = "region",
    raise_on_error: bool = False,
) -> tuple[list[dict], int]:
    """Paginated, filterable, sortable list of persona-scoped sites in territory.

    Set `raise_on_error=True` to surface DB failures.
    """
    from sqlalchemy import text

    from libs.database.fuzzy_search import fuzzy_params, fuzzy_score, fuzzy_where

    session = _open_session()
    try:
        scope = _get_directory_query_scope(
            session, user_id, tenant_id, persona, territory_scope
        )
        if scope is None:
            return [], 0

        # Normalize at the boundary: whitespace-only search must behave like no
        # search (an empty query would build :substr='%%' and match every row).
        search = (search or "").strip() or None

        # Publication counts are an MSL-only metric; TAM never sees them.
        include_publications = scope.persona_code == "msl"
        sort_by_publication_count = (
            include_publications and sort_by == "publication_count"
        )
        defer_publication_counts = (
            include_publications and not sort_by_publication_count
        )

        sort_column = _SITE_LIST_SORT_MAP.get(sort_by, "s.site_name")
        if sort_by == "publication_count" and not include_publications:
            sort_column = "s.site_name"
        sort_direction = "ASC" if sort_order.lower() != "desc" else "DESC"
        offset = max(0, (int(page) - 1) * int(limit))

        params: dict[str, Any] = {
            "tenant_id": scope.tenant_uuid,
            "persona": scope.row_persona,
            "limit": int(limit),
            "offset": offset,
            "require_user_hcp_alignment": scope.require_user_hcp_alignment,
            "user_id": user_id,
        }
        if include_publications:
            params["row_persona"] = scope.row_persona
            params["tenant_wide_access"] = scope.tenant_wide_access
            params["eco_names"] = scope.eco_names
        where_clauses = [
            "s.tenant_id = :tenant_id",
            "COALESCE(s.is_corporate_parent, FALSE) = FALSE",
            """
            COALESCE(LOWER(site_persona.persona_code), 'tam') = :persona
            """,
        ]
        if not scope.tenant_wide_access:
            where_clauses.insert(1, "s.ecosystem_name = ANY(:eco_names)")
            params["eco_names"] = scope.eco_names
        if scope.require_user_hcp_alignment:
            where_clauses.append(_SITE_USER_ALIGNMENT_FILTER.strip())
        # Fuzzy relevance search (shared across tenants). site_name is the
        # trigram-indexed primary column; city / state / corp name / site_type
        # match by substring only. The same columns searched before, now typo-
        # tolerant and ranked. Gated on `search` so the no-search path is unchanged.
        site_search_cols = (
            "s.site_name",
            ["s.city", "s.state", "c.site_name", "s.site_type"],
        )
        if search:
            where_clauses.append(fuzzy_where(*site_search_cols))
            params.update(fuzzy_params(search))
        where_sql = " AND ".join(where_clauses)

        # Per-site HCP counts and LN patient metrics live in their own CTEs
        # (joined below as hc/ln). They are appended after the static-metric
        # pivot, which is always the final CTE emitted above, so this starts
        # with a leading comma.
        site_metric_ctes = """
            , site_hcp_counts AS (
                SELECT
                    af.site_id,
                    COUNT(DISTINCT af.hcp_id) AS total_number_of_hcp
                FROM public.hcp_affiliation af
                WHERE af.tenant_id = :tenant_id
                GROUP BY af.site_id
            ),
            site_ln_patient_metrics AS (
                SELECT
                    site_id,
                    MAX(metric_value) AS number_of_unique_patients_diagnosed
                FROM public.hcp_metrics
                WHERE tenant_id = :tenant_id
                  AND site_id IS NOT NULL
                  AND metric_name = 'NUMBER OF UNIQUE PATIENTS DIAGNOSED'
                GROUP BY site_id
            )
        """

        if sort_by_publication_count:
            with_sql = _build_msl_site_list_publication_with_clause(
                where_sql, site_metric_ctes
            )
            publication_select = (
                "COALESCE(spc.publication_count, 0) AS publication_count,"
            )
            publication_join = (
                "LEFT JOIN site_publication_counts spc ON spc.site_id = s.site_id"
            )
        else:
            with_sql = "WITH " + _SITE_STATIC_METRIC_PIVOT_CTE + site_metric_ctes
            publication_select = ""
            publication_join = ""

        # When searching, rank by relevance first; the requested sort (incl. an
        # explicit MSL publication_count sort) becomes the tiebreak. Otherwise
        # keep the plain sort and emit no score column (byte-identical path).
        if search:
            score_expr = fuzzy_score(*site_search_cols)
            search_score_select = f"\n                {score_expr} AS _search_score,"
            order_by_sql = (
                f"_search_score DESC, {sort_column} {sort_direction} NULLS LAST"
            )
        else:
            search_score_select = ""
            order_by_sql = f"{sort_column} {sort_direction} NULLS LAST"

        sql = f"""
            {with_sql}
            SELECT
                s.source_site_id AS site_mdm_id,
                s.site_name,
                s.address_line_1 AS site_address_1,
                s.city AS site_city,
                s.state AS site_state,
                s.postal_code AS site_zip,
                s.site_type,
                s.site_sub_type,
                c.site_name AS corp_name,
                s.account_priority,
                hc.total_number_of_hcp,
                ln.number_of_unique_patients_diagnosed,
                gsm.genentech_discount_program_eligible_flag,{search_score_select}
                {publication_select}
                COUNT(*) OVER () AS _total
            FROM public.site s
            LEFT JOIN public.personas site_persona
                ON site_persona.id = s.persona_id
               AND site_persona.tenant_id = s.tenant_id
            LEFT JOIN public.site c ON c.site_id = s.parent_site_id
            LEFT JOIN site_static_metric_pivot gsm ON gsm.site_id = s.site_id
            LEFT JOIN site_hcp_counts hc ON hc.site_id = s.site_id
            LEFT JOIN site_ln_patient_metrics ln ON ln.site_id = s.site_id
            {publication_join}
            WHERE {where_sql}
            ORDER BY {order_by_sql}
            LIMIT :limit OFFSET :offset
        """

        result = session.execute(text(sql), params)
        rows = _rows_as_dicts(result)
        total = int(rows[0]["_total"]) if rows else 0
        for row in rows:
            row.pop("_total", None)
            row.pop("_search_score", None)
        if defer_publication_counts and rows:
            counts = _fetch_site_publication_counts_by_mdm_ids(
                session,
                scope,
                user_id,
                [row.get("site_mdm_id") for row in rows],
                raise_on_error=raise_on_error,
            )
            _attach_site_publication_counts(rows, counts)
        return rows, total
    except Exception as exc:
        logger.error("list_sites_for_tam failed user_id=%s err=%s", user_id, exc)
        if raise_on_error:
            raise
        return [], 0
    finally:
        session.close()


_SITE_DETAIL_SQL = (
    """
WITH site_metric_pivot AS (
    SELECT
        site_id,
        MAX(CASE WHEN metric_name = 'NUMBER OF UNIQUE PATIENTS DIAGNOSED' THEN metric_value END) AS number_of_unique_patients_diagnosed,
        MAX(CASE WHEN metric_name = 'NUMBER OF UNIQUE STANDARD THERAPY PATIENTS' THEN metric_value END) AS number_of_unique_standard_therapy_patients,
        MAX(CASE WHEN metric_name = 'NUMBER OF UNIQUE ADVANCED THERAPY PATIENTS' THEN metric_value END) AS number_of_unique_advanced_therapy_patients,
        MAX(CASE WHEN metric_name = 'NUMBER OF ALL RHEUMS' THEN metric_value END) AS number_of_all_rheums,
        MAX(CASE WHEN metric_name = 'NUMBER OF ALL NEPHS' THEN metric_value END) AS number_of_all_nephs,
        MAX(CASE WHEN metric_name = 'TOTAL NUMBER OF HCP' THEN metric_value END) AS total_number_of_hcp,
        MAX(CASE WHEN metric_name = 'BENLYSTA SC' THEN metric_value END) AS benlysta_sc,
        MAX(CASE WHEN metric_name = 'BENLYSTA IV' THEN metric_value END) AS benlysta_iv,
        MAX(CASE WHEN metric_name = 'RTX OR BIOSIMILARS' THEN metric_value END) AS rtx_or_biosimilars,
        MAX(CASE WHEN metric_name = 'SAPHNELO' THEN metric_value END) AS saphnelo
    FROM public.hcp_metrics
    WHERE tenant_id = :tenant_id
      AND site_id IS NOT NULL
    GROUP BY site_id
),
"""
    + _SITE_STATIC_METRIC_PIVOT_CTE
    + """
SELECT
    s.source_site_id AS site_mdm_id,
    s.site_name,
    s.address_line_1 AS site_address_1,
    s.address_line_2 AS site_address_2,
    s.city AS site_city,
    s.state AS site_state,
    s.postal_code AS site_zip,
    s.site_type,
    s.site_sub_type,
    s.latitude AS site_latitude,
    s.longitude AS site_longitude,
    s.ecosystem_code AS site_ecosystem_code,
    s.ecosystem_name AS site_ecosystem_name,
    s.account_priority,
    gsm.genentech_discount_program_eligible_flag,
    gsm.actemra_target_flag,
    gsm.actemra_iv_sc_sales_2h25,
    gsm.actemra_iv_sales_2h25,
    gsm.actemra_sc_sales_2h25,
    gsm.actemra_iv_ms_q4_25,
    gsm.actemra_sc_ms_q4_25,
    c.source_site_id AS corp_mdm_id,
    c.site_name AS corp_name,
    c.address_line_1 AS corp_address_1,
    c.address_line_2 AS corp_address_2,
    c.city AS corp_city,
    c.state AS corp_state,
    c.postal_code AS corp_zip,
    c.site_type AS corp_type,
    c.site_sub_type AS corp_sub_type,
    m.number_of_unique_patients_diagnosed,
    m.number_of_unique_standard_therapy_patients,
    m.number_of_unique_advanced_therapy_patients,
    m.number_of_all_rheums,
    m.number_of_all_nephs,
    m.total_number_of_hcp,
    m.benlysta_sc,
    m.benlysta_iv,
    m.rtx_or_biosimilars,
    m.saphnelo
FROM public.site s
LEFT JOIN public.personas site_persona
    ON site_persona.id = s.persona_id
   AND site_persona.tenant_id = s.tenant_id
LEFT JOIN public.site c ON c.site_id = s.parent_site_id
LEFT JOIN site_metric_pivot m ON m.site_id = s.site_id
LEFT JOIN site_static_metric_pivot gsm ON gsm.site_id = s.site_id
WHERE s.tenant_id = :tenant_id
  AND s.source_site_id = :site_mdm_id
  AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
  AND s.ecosystem_name = ANY(:eco_names)
  AND COALESCE(LOWER(site_persona.persona_code), 'tam') = :persona
LIMIT 1
"""
)


def get_site_detail(
    user_id: str,
    site_mdm_id: Any,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    territory_scope: Optional[str] = "region",
    raise_on_error: bool = False,
) -> Optional[dict]:
    """Single site record with corp parent + full metric pivot.

    Territory scoping is enforced: the site's `ecosystem_name` must belong to
    the selected user's persona-scoped ecosystems. Returns `None` for sites outside the territory.
    Set `raise_on_error=True` to surface DB errors.
    """
    from sqlalchemy import text

    session = _open_session()
    try:
        scope = _get_directory_query_scope(
            session, user_id, tenant_id, persona, territory_scope
        )
        if scope is None:
            return None
        sql_text = _apply_site_detail_scope_sql(_SITE_DETAIL_SQL, scope)
        result = session.execute(
            text(sql_text),
            {
                "tenant_id": scope.tenant_uuid,
                "user_id": user_id,
                "site_mdm_id": str(site_mdm_id),
                "eco_names": scope.eco_names,
                "persona": scope.row_persona,
                "require_user_hcp_alignment": scope.require_user_hcp_alignment,
            },
        )
        row = result.first()
        if row is None:
            return None
        return dict(row._mapping)
    except Exception as exc:
        logger.error("get_site_detail failed site_mdm_id=%s err=%s", site_mdm_id, exc)
        if raise_on_error:
            raise
        return None
    finally:
        session.close()


def list_hcps_at_site(
    site_mdm_id: Any,
    user_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    persona: Optional[str] = None,
    raise_on_error: bool = False,
) -> list[dict]:
    """All HCPs affiliated to a site: `[{hcp_mdm_id, hcp_name}, ...]`.

    When `user_id` is supplied the results are scoped to the selected user's
    row persona. Callers that don't pass a `user_id` get the tenant-level list
    for the requested row persona, so avoid this path for authenticated endpoints.
    """
    from sqlalchemy import text

    session = _open_session()
    try:
        persona_code = _normalize_persona_code(persona)
        row_persona = _structured_row_persona(persona_code)
        if user_id:
            scope = _get_persona_query_scope(session, user_id, tenant_id, persona_code)
            if scope is None:
                return []
            sql = f"""
                SELECT DISTINCT
                    h.source_hcp_id AS hcp_mdm_id,
                    h.full_name AS hcp_name
                FROM public.hcp h
                LEFT JOIN public.personas hcp_persona
                    ON hcp_persona.id = h.persona_id
                   AND hcp_persona.tenant_id = h.tenant_id
                JOIN public.hcp_affiliation af ON af.hcp_id = h.hcp_id
                JOIN public.site s ON s.site_id = af.site_id
                WHERE h.tenant_id = :tenant_id
                  AND s.source_site_id = :site_mdm_id
                  AND h.full_name IS NOT NULL
                  AND h.source_hcp_id IS NOT NULL
                  {"AND h.ecosystem_name = ANY(:eco_names)" if not scope.tenant_wide_access else ""}
                  AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :persona
                """
            params = {
                "tenant_id": scope.tenant_uuid,
                "site_mdm_id": str(site_mdm_id),
                "persona": scope.row_persona,
            }
            if not scope.tenant_wide_access:
                params["eco_names"] = scope.eco_names
        else:
            tenant_uuid = get_tenant_id_by_name(_resolve_tenant_name(tenant_id))
            if not tenant_uuid:
                return []
            sql = """
                SELECT DISTINCT
                    h.source_hcp_id AS hcp_mdm_id,
                    h.full_name AS hcp_name
                FROM public.hcp h
                LEFT JOIN public.personas hcp_persona
                    ON hcp_persona.id = h.persona_id
                   AND hcp_persona.tenant_id = h.tenant_id
                JOIN public.hcp_affiliation af ON af.hcp_id = h.hcp_id
                JOIN public.site s ON s.site_id = af.site_id
                WHERE h.tenant_id = :tenant_id
                  AND s.source_site_id = :site_mdm_id
                  AND h.full_name IS NOT NULL
                  AND h.source_hcp_id IS NOT NULL
                  AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = :persona
                """
            params = {
                "tenant_id": tenant_uuid,
                "site_mdm_id": str(site_mdm_id),
                "persona": row_persona,
            }
        result = session.execute(text(sql), params)
        return _rows_as_dicts(result)
    except Exception as exc:
        logger.error("list_hcps_at_site failed site_mdm_id=%s err=%s", site_mdm_id, exc)
        if raise_on_error:
            raise
        return []
    finally:
        session.close()


# ---------------------------------------------------------------------------
# crm_schema_service
# ---------------------------------------------------------------------------


def list_aligned_hcps_for_tam(
    user_id: str,
    tenant_id: Optional[str] = None,
    raise_on_error: bool = False,
) -> list[dict]:
    """HCPs aligned to this field user as `[{hcp_mdm_id, hcp_name}, ...]`.

    Set `raise_on_error=True` to surface DB failures.
    """
    from sqlalchemy import text

    session = _open_session()
    try:
        tenant_uuid = get_tenant_id_by_name(_resolve_tenant_name(tenant_id))
        if not tenant_uuid:
            return []
        result = session.execute(
            text(
                """
                WITH field_user_persona AS (
                    SELECT lower(coalesce(p.persona_code, u.persona, 'tam')) AS persona_code
                    FROM public.users u
                    LEFT JOIN public.persona_mapping pm
                        ON pm.tenant_id = u.tenant_id
                       AND pm.user_id = u.id
                    LEFT JOIN public.personas p
                        ON p.tenant_id = pm.tenant_id
                       AND p.id = pm.persona_id
                    WHERE u.tenant_id = :tenant_id
                      AND lower(u.provider_user_id) = lower(:user_id)
                    LIMIT 1
                )
                SELECT
                    h.source_hcp_id AS hcp_mdm_id,
                    h.full_name AS hcp_name
                FROM public.hcp h
                JOIN public.field_hcp_alignment a ON a.hcp_id = h.hcp_id
                LEFT JOIN public.personas hcp_persona
                    ON hcp_persona.id = h.persona_id
                   AND hcp_persona.tenant_id = h.tenant_id
                LEFT JOIN public.users alignment_user
                    ON alignment_user.id = a.user_id
                WHERE a.tenant_id = :tenant_id
                  AND COALESCE(alignment_user.provider_user_id, a.territory_id) = :user_id
                  AND COALESCE(LOWER(hcp_persona.persona_code), 'tam') = coalesce((SELECT persona_code FROM field_user_persona), 'tam')
                  AND h.full_name IS NOT NULL
                  AND h.source_hcp_id IS NOT NULL
                """
            ),
            {"tenant_id": tenant_uuid, "user_id": user_id},
        )
        return _rows_as_dicts(result)
    except Exception as exc:
        logger.error("list_aligned_hcps_for_tam failed user_id=%s err=%s", user_id, exc)
        if raise_on_error:
            raise
        return []
    finally:
        session.close()
