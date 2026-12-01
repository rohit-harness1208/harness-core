"""
Structured data provider backed by the structured-data Postgres tables.

Queries join through public.users + public.persona_mapping to resolve the
user's ecosystem scope and filter all data to the relevant territory.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from libs.database.tenant_repository import get_tenant_id_by_name

logger = logging.getLogger(__name__)

HCP_DATAFRAME_COLUMNS = (
    "hcp_mdm_id",
    "site_mdm_id",
    "corp_mdm_id",
    "hcp_npi_number",
    "hcp_name",
    "hcp_first_name",
    "hcp_last_name",
    "primary_phyn_spcl_desc",
    "secondary_phyn_spcl_desc",
    "hcp_type",
    "hcp_sub_type",
    "hcp_years_in_practice",
    "hcp_gender",
    "hcp_commercial_fieldteam_target",
    "hcp_commercial_npp_target",
    "hcp_ecosystem_code",
    "hcp_ecosystem_name",
    "hcp_flag_kaiser_exclusion",
    "hcp_flag_pdr_opt_out",
    "hcp_flag_do_not_call",
    "hcp_address_1",
    "hcp_address_2",
    "hcp_city",
    "hcp_state",
    "hcp_zip",
    "hcp_latitude",
    "hcp_longitude",
    "site_name",
    "site_address_1",
    "site_address_2",
    "site_city",
    "site_state",
    "site_zip",
    "site_type",
    "site_sub_type",
    "site_latitude",
    "site_longitude",
    "site_ecosystem_code",
    "site_ecosystem_name",
    "corp_name",
    "corp_address_1",
    "corp_address_2",
    "corp_city",
    "corp_state",
    "corp_zip",
    "corp_type",
    "corp_sub_type",
    "corp_latitude",
    "corp_longitude",
    "hcp_personas",
    "total_diagnosed_ln_patient_count",
    "advanced_therapy_for_ln_patients_count",
    "standard_therapy_for_ln_patients_count",
    "benlysta_sc",
    "benlysta_iv",
    "rtx_or_biosimilars",
    "saphnelo",
    "target_site_affiliation",
    "field_npp_indicator",
    "tam",
    "top_1_driver",
    "top_2_driver",
    "top_1_barrier",
    "top_2_barrier",
    "account_priority",
)
SITE_DATAFRAME_COLUMNS = (
    "site_mdm_id",
    "corp_mdm_id",
    "site_name",
    "site_address_1",
    "site_address_2",
    "site_city",
    "site_state",
    "site_zip",
    "site_type",
    "site_sub_type",
    "site_latitude",
    "site_longitude",
    "site_ecosystem_code",
    "site_ecosystem_name",
    "corp_name",
    "corp_address_1",
    "corp_address_2",
    "corp_city",
    "corp_state",
    "corp_zip",
    "corp_type",
    "corp_sub_type",
    "corp_latitude",
    "corp_longitude",
    "account_priority",
    "number_of_unique_patients_diagnosed",
    "number_of_unique_standard_therapy_patients",
    "number_of_unique_advanced_therapy_patients",
    "number_of_all_rheums",
    "number_of_all_nephs",
    "total_number_of_hcp",
    "benlysta_sc",
    "benlysta_iv",
    "rtx_or_biosimilars",
    "saphnelo",
    "genentech_discount_program_eligible_flag",
    "actemra_target_flag",
    "actemra_iv_sc_sales_2h25",
    "actemra_iv_sales_2h25",
    "actemra_sc_sales_2h25",
    "actemra_iv_ms_q4_25",
    "actemra_sc_ms_q4_25",
)
INTERACTIONS_DATAFRAME_COLUMNS = (
    "crm_call_id",
    "mdm_id",
    "crm_call_datetime",
    "crm_ecosystem_name",
    "crm_user_id",
    "crm_user_name",
    "aggregated_notes",
    "crm_call_topic",
    "crm_product_name",
    "crm_call_notes",
    "crm_insight_text",
)
NBA_DATAFRAME_COLUMNS = (
    "mdm_id",
    "unix_id",
    "action_taken",
    "published_date",
    "channel",
    "dismissed_reasons",
    "alert_program_name",
    "product_brand_name",
    "reason_text",
    "call_objective",
    "is_urgent",
    "priority",
    "score",
    "expiry_date",
)
PUBLICATIONS_DATAFRAME_COLUMNS = (
    "hcp_id",
    "hcp_name",
    "hcp_site",
    "hcp_specialty",
    "pmid",
    "title",
    "authors",
    "mesh_terms",
    "journal",
    "pub_date",
    "pub_url",
    "doi",
    "doi_url",
    "publication_url",
    "pmc_id",
    "pdf_indexed",
    "is_verified_by_hcp",
    "is_lupus_nephritis",
    "is_immunology",
    "is_rheumatology",
    "is_nephrology",
    "is_clinical_trial",
    "nct_id",
    "trial_sponsor",
    "trial_phase",
    "trial_url",
    "total_coauthors",
)
SALES_DATAFRAME_COLUMNS = (
    "site_mdm_id",
    "product_brand_name",
    "date_year_month",
    "product_qty",
    "monthly_product_share",
    "monthly_adv_therapy_share",
)
TAM_DATAFRAME_COLUMNS = (
    "unix_id",
    "first_name",
    "last_name",
    "assignment_start_date",
    "assignment_end_date",
    "ecosystem_code",
    "ecosystem_name",
    "product_brand_name",
    "therapeutic_area_description",
)

DEFAULT_PERSONA = "tam"
TLL_PERSONA = "tll"
MSL_PERSONA = "msl"
EXPANDED_STRUCTURED_ACCESS_PERSONAS = {DEFAULT_PERSONA, MSL_PERSONA, TLL_PERSONA}


@dataclass(frozen=True)
class StructuredDataContract:
    persona: str
    hcp_columns: tuple[str, ...] = HCP_DATAFRAME_COLUMNS
    site_columns: tuple[str, ...] = SITE_DATAFRAME_COLUMNS
    interactions_columns: tuple[str, ...] = INTERACTIONS_DATAFRAME_COLUMNS
    nba_columns: tuple[str, ...] = NBA_DATAFRAME_COLUMNS
    publications_columns: tuple[str, ...] = PUBLICATIONS_DATAFRAME_COLUMNS
    sales_columns: tuple[str, ...] = SALES_DATAFRAME_COLUMNS
    user_columns: tuple[str, ...] = TAM_DATAFRAME_COLUMNS


def _normalize_persona(persona: Optional[str]) -> str:
    normalized = (persona or DEFAULT_PERSONA).strip().lower()
    return normalized or DEFAULT_PERSONA


def _structured_row_persona(persona: Optional[str]) -> str:
    """Map selected persona to the structured row persona used for scoping."""
    normalized = _normalize_persona(persona)
    return DEFAULT_PERSONA if normalized == TLL_PERSONA else normalized


def _has_tenant_wide_structured_access(persona: Optional[str]) -> bool:
    """Expanded personas are not narrowed by ecosystem, only by row persona."""
    return _normalize_persona(persona) in EXPANDED_STRUCTURED_ACCESS_PERSONAS


def get_structured_data_contract(
    persona: Optional[str] = None,
) -> StructuredDataContract:
    return StructuredDataContract(persona=_normalize_persona(persona))


SITE_STATIC_METRIC_PIVOT_CTE = """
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


def _empty_dataframe(columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def _rows_to_dataframe(rows: list[dict], columns: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(columns))


def _dedupe_non_empty(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def get_hcp_dataframe(
    user_id: str,
    tenant_id: str = "gene",
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    return _get_hcp_df_from_db(user_id, tenant_id, limit=limit, persona=persona)


def get_site_dataframe(
    user_id: str,
    tenant_id: str = "gene",
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    return _get_site_df_from_db(user_id, tenant_id, limit=limit, persona=persona)


def get_interactions_dataframe(
    user_id: str,
    tenant_id: str = "gene",
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    return _get_interactions_df_from_db(
        user_id, tenant_id, limit=limit, persona=persona
    )


def get_nba_dataframe(
    user_id: str,
    tenant_id: str = "gene",
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    return _get_nba_df_from_db(user_id, tenant_id, limit=limit, persona=persona)


def get_publications_dataframe(
    user_id: str,
    tenant_id: str = "gene",
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    return _get_publications_df_from_db(
        user_id, tenant_id, limit=limit, persona=persona
    )


def get_sales_dataframe(
    user_id: str,
    tenant_id: str = "gene",
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    return _get_sales_df_from_db(user_id, tenant_id, limit=limit, persona=persona)


def get_tam_dataframe(
    user_id: str,
    tenant_id: str = "gene",
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    return _get_tam_df_from_db(user_id, tenant_id, limit=limit, persona=persona)


# ---------------------------------------------------------------------------
# DB implementations — TAM-scoped via ecosystem
# ---------------------------------------------------------------------------


def _resolve_persona_ecosystems(
    user_id: str,
    tenant_id: str,
    session,
    tenant_uuid=None,
    persona: Optional[str] = None,
) -> tuple[list[str], list[str]]:
    """Resolve ecosystem codes/names for a user's persona mapping.

    Callers that already have the tenant UUID (e.g. from a prior
    `get_tenant_id_by_name` call) can pass it via `tenant_uuid` to avoid a
    redundant tenant lookup (each lookup opens its own DB session).
    """
    from sqlalchemy import text

    persona_code = _normalize_persona(persona)
    if tenant_uuid is None:
        tenant_uuid = get_tenant_id_by_name(tenant_id)
    if not tenant_uuid:
        logger.warning("Tenant not found for DB structured query: %s", tenant_id)
        return [], []

    result = session.execute(
        text(
            """
            SELECT eco.ecosystem_code, eco.ecosystem_name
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
            WHERE u.provider_user_id = :user_id
              AND u.tenant_id = :tenant_id
              AND LOWER(p.persona_code) = :persona
            """
        ),
        {"user_id": user_id, "tenant_id": tenant_uuid, "persona": persona_code},
    )
    codes: list[str] = []
    names: list[str] = []
    for row in result:
        code = row[0]
        name = row[1]
        if code:
            codes.append(code)
        if name:
            names.append(name)
    codes = _dedupe_non_empty(codes)
    names = _dedupe_non_empty(names)
    if not codes and not names:
        logger.warning(
            "No ecosystem mapping found for user %s persona=%s, DB query will return empty",
            user_id,
            persona_code,
        )
    return codes, names


def _resolve_tam_ecosystems(
    user_id: str,
    tenant_id: str,
    session,
    tenant_uuid=None,
) -> tuple[list[str], list[str]]:
    """Backward-compatible wrapper for legacy TAM-scoped callers/tests."""
    return _resolve_persona_ecosystems(
        user_id, tenant_id, session, tenant_uuid=tenant_uuid, persona=DEFAULT_PERSONA
    )


def _get_hcp_df_from_db(
    user_id: str,
    tenant_id: str,
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    from sqlalchemy import text

    from libs.database.sync_session import SyncSessionLocal

    session = SyncSessionLocal()
    try:
        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return _empty_dataframe(HCP_DATAFRAME_COLUMNS)
        tenant_wide_access = _has_tenant_wide_structured_access(persona)
        eco_names = []
        if not tenant_wide_access:
            _, eco_names = _resolve_persona_ecosystems(
                user_id, tenant_id, session, tenant_uuid=tenant_uuid, persona=persona
            )
            if not eco_names:
                return _empty_dataframe(HCP_DATAFRAME_COLUMNS)
        persona_code = _structured_row_persona(persona)

        sql = text(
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
                WHERE hcp_id IS NOT NULL
                GROUP BY hcp_id
            )
            SELECT
                h.source_hcp_id AS hcp_mdm_id,
                s.source_site_id AS site_mdm_id,
                COALESCE(c.source_site_id, s.source_corp_id) AS corp_mdm_id,
                h.npi_number AS hcp_npi_number,
                h.full_name AS hcp_name,
                h.first_name AS hcp_first_name,
                h.last_name AS hcp_last_name,
                h.primary_specialty AS primary_phyn_spcl_desc,
                h.secondary_specialty AS secondary_phyn_spcl_desc,
                h.hcp_type,
                h.hcp_sub_type,
                h.years_in_practice AS hcp_years_in_practice,
                h.gender AS hcp_gender,
                h.commercial_fieldteam_target AS hcp_commercial_fieldteam_target,
                h.commercial_npp_target AS hcp_commercial_npp_target,
                h.ecosystem_code AS hcp_ecosystem_code,
                h.ecosystem_name AS hcp_ecosystem_name,
                h.kaiser_exclusion_flag AS hcp_flag_kaiser_exclusion,
                h.pdr_opt_out_flag AS hcp_flag_pdr_opt_out,
                h.do_not_call_flag AS hcp_flag_do_not_call,
                h.address_line_1 AS hcp_address_1,
                h.address_line_2 AS hcp_address_2,
                h.city AS hcp_city,
                h.state AS hcp_state,
                h.postal_code AS hcp_zip,
                h.latitude AS hcp_latitude,
                h.longitude AS hcp_longitude,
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
                c.site_name AS corp_name,
                c.address_line_1 AS corp_address_1,
                c.address_line_2 AS corp_address_2,
                c.city AS corp_city,
                c.state AS corp_state,
                c.postal_code AS corp_zip,
                c.site_type AS corp_type,
                c.site_sub_type AS corp_sub_type,
                c.latitude AS corp_latitude,
                c.longitude AS corp_longitude,
                a.hcp_persona_segment AS hcp_personas,
                m.total_diagnosed_ln_patient_count,
                m.advanced_therapy_for_ln_patients_count,
                m.standard_therapy_for_ln_patients_count,
                m.benlysta_sc,
                m.benlysta_iv,
                m.rtx_or_biosimilars,
                m.saphnelo,
                CASE
                    WHEN a.target_site_flag IS TRUE THEN 'Y'
                    WHEN a.target_site_flag IS FALSE THEN 'N'
                    ELSE NULL
                END AS target_site_affiliation,
                a.field_npp_indicator,
                COALESCE(alignment_user.provider_user_id, a.territory_id) AS tam,
                a.top_1_driver,
                a.top_2_driver,
                a.top_1_barrier,
                a.top_2_barrier,
                COALESCE(a.priority_tier, s.account_priority) AS account_priority
            FROM public.hcp h
            LEFT JOIN public.hcp_affiliation af
                ON af.hcp_id = h.hcp_id AND af.is_primary IS TRUE
            LEFT JOIN public.site s
                ON s.site_id = af.site_id
            LEFT JOIN public.site c
                ON c.site_id = s.parent_site_id
            LEFT JOIN public.field_hcp_alignment a
                ON a.hcp_id = h.hcp_id AND COALESCE(a.is_current, TRUE)
            LEFT JOIN public.users alignment_user
                ON alignment_user.id = a.user_id
            LEFT JOIN hcp_metric_pivot m
                ON m.hcp_id = h.hcp_id
            WHERE h.tenant_id = :tenant_id
              {ecosystem_filter}
              AND COALESCE(
                  (
                      SELECT LOWER(hcp_persona.persona_code)
                      FROM public.personas hcp_persona
                      WHERE hcp_persona.id = h.persona_id
                        AND hcp_persona.tenant_id = h.tenant_id
                  ),
                  'tam'
              ) = :persona
            """.format(
                ecosystem_filter=(
                    ""
                    if tenant_wide_access
                    else "AND h.ecosystem_name = ANY(:eco_names)"
                )
            )
            + (" LIMIT :limit" if limit is not None else "")
        )
        params = {
            "tenant_id": tenant_uuid,
            "persona": persona_code,
        }
        if not tenant_wide_access:
            params["eco_names"] = eco_names
        if limit is not None:
            params["limit"] = int(limit)
        result = session.execute(sql, params)
        rows = [dict(r._mapping) for r in result]
        return _rows_to_dataframe(rows, HCP_DATAFRAME_COLUMNS)
    finally:
        session.close()


def _get_site_df_from_db(
    user_id: str,
    tenant_id: str,
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    from sqlalchemy import text

    from libs.database.sync_session import SyncSessionLocal

    session = SyncSessionLocal()
    try:
        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return _empty_dataframe(SITE_DATAFRAME_COLUMNS)
        tenant_wide_access = _has_tenant_wide_structured_access(persona)
        eco_names = []
        if not tenant_wide_access:
            _, eco_names = _resolve_persona_ecosystems(
                user_id, tenant_id, session, tenant_uuid=tenant_uuid, persona=persona
            )
            if not eco_names:
                return _empty_dataframe(SITE_DATAFRAME_COLUMNS)
        persona_code = _structured_row_persona(persona)

        sql = text(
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
                WHERE site_id IS NOT NULL
                GROUP BY site_id
            ),
            """
            + SITE_STATIC_METRIC_PIVOT_CTE
            + """
            SELECT
                s.source_site_id AS site_mdm_id,
                COALESCE(c.source_site_id, s.source_corp_id) AS corp_mdm_id,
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
                c.site_name AS corp_name,
                c.address_line_1 AS corp_address_1,
                c.address_line_2 AS corp_address_2,
                c.city AS corp_city,
                c.state AS corp_state,
                c.postal_code AS corp_zip,
                c.site_type AS corp_type,
                c.site_sub_type AS corp_sub_type,
                c.latitude AS corp_latitude,
                c.longitude AS corp_longitude,
                s.account_priority,
                m.number_of_unique_patients_diagnosed,
                m.number_of_unique_standard_therapy_patients,
                m.number_of_unique_advanced_therapy_patients,
                m.number_of_all_rheums,
                m.number_of_all_nephs,
                m.total_number_of_hcp,
                m.benlysta_sc,
                m.benlysta_iv,
                m.rtx_or_biosimilars,
                m.saphnelo,
                gsm.genentech_discount_program_eligible_flag,
                gsm.actemra_target_flag,
                gsm.actemra_iv_sc_sales_2h25,
                gsm.actemra_iv_sales_2h25,
                gsm.actemra_sc_sales_2h25,
                gsm.actemra_iv_ms_q4_25,
                gsm.actemra_sc_ms_q4_25
            FROM public.site s
            LEFT JOIN public.site c
                ON c.site_id = s.parent_site_id
            LEFT JOIN site_metric_pivot m
                ON m.site_id = s.site_id
            LEFT JOIN site_static_metric_pivot gsm
                ON gsm.site_id = s.site_id
            WHERE s.tenant_id = :tenant_id
              {ecosystem_filter}
              AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
              AND COALESCE(
                  (
                      SELECT LOWER(site_persona.persona_code)
                      FROM public.personas site_persona
                      WHERE site_persona.id = s.persona_id
                        AND site_persona.tenant_id = s.tenant_id
                  ),
                  'tam'
              ) = :persona
            """.format(
                ecosystem_filter=(
                    ""
                    if tenant_wide_access
                    else "AND s.ecosystem_name = ANY(:eco_names)"
                )
            )
            + (" LIMIT :limit" if limit is not None else "")
        )
        params = {"tenant_id": tenant_uuid, "persona": persona_code}
        if not tenant_wide_access:
            params["eco_names"] = eco_names
        if limit is not None:
            params["limit"] = int(limit)
        result = session.execute(sql, params)
        rows = [dict(r._mapping) for r in result]
        return _rows_to_dataframe(rows, SITE_DATAFRAME_COLUMNS)
    finally:
        session.close()


def _get_interactions_df_from_db(
    user_id: str,
    tenant_id: str,
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    from sqlalchemy import text

    from libs.database.sync_session import SyncSessionLocal

    session = SyncSessionLocal()
    try:
        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return _empty_dataframe(INTERACTIONS_DATAFRAME_COLUMNS)
        tenant_wide_access = _has_tenant_wide_structured_access(persona)
        eco_names = []
        if not tenant_wide_access:
            _, eco_names = _resolve_persona_ecosystems(
                user_id, tenant_id, session, tenant_uuid=tenant_uuid, persona=persona
            )
            if not eco_names:
                return _empty_dataframe(INTERACTIONS_DATAFRAME_COLUMNS)
        persona_code = _structured_row_persona(persona)

        sql = text(
            """
            SELECT
                i.source_interaction_id AS crm_call_id,
                COALESCE(i.source_hcp_id, h.source_hcp_id) AS mdm_id,
                TO_CHAR(i.interaction_ts AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS') AS crm_call_datetime,
                COALESCE(i.source_ecosystem_name, h.ecosystem_name, s.ecosystem_name) AS crm_ecosystem_name,
                COALESCE(i.source_persona_id, interaction_user.provider_user_id) AS crm_user_id,
                COALESCE(
                    i.source_persona_name,
                    NULLIF(TRIM(CONCAT_WS(' ', interaction_user.first_name, interaction_user.last_name)), ''),
                    interaction_user.provider_user_id
                ) AS crm_user_name,
                i.aggregated_notes,
                i.topic AS crm_call_topic,
                COALESCE(i.source_product_name, pr.brand_name) AS crm_product_name,
                i.notes AS crm_call_notes,
                i.insight_text AS crm_insight_text
            FROM public.hcp_interactions i
            LEFT JOIN public.hcp h
                ON h.hcp_id = i.hcp_id
            LEFT JOIN public.site s
                ON s.site_id = i.site_id
            LEFT JOIN public.users interaction_user
                ON interaction_user.id = i.user_id
            LEFT JOIN public.product pr
                ON pr.product_id = i.product_id
            WHERE i.tenant_id = :tenant_id
              {ecosystem_filter}
              AND COALESCE(
                  (
                      SELECT LOWER(hcp_persona.persona_code)
                      FROM public.personas hcp_persona
                      WHERE hcp_persona.id = h.persona_id
                        AND hcp_persona.tenant_id = h.tenant_id
                  ),
                  (
                      SELECT LOWER(site_persona.persona_code)
                      FROM public.personas site_persona
                      WHERE site_persona.id = s.persona_id
                        AND site_persona.tenant_id = s.tenant_id
                  ),
                  CASE WHEN i.source_system = 'medical' THEN 'msl' END,
                  'tam'
              ) = :persona
            ORDER BY i.interaction_ts DESC
            """.format(
                ecosystem_filter=(
                    ""
                    if tenant_wide_access
                    else "AND COALESCE(i.source_ecosystem_name, h.ecosystem_name, s.ecosystem_name) = ANY(:eco_names)"
                )
            )
            + (" LIMIT :limit" if limit is not None else "")
        )
        params = {
            "tenant_id": tenant_uuid,
            "persona": persona_code,
        }
        if not tenant_wide_access:
            params["eco_names"] = eco_names
        if limit is not None:
            params["limit"] = int(limit)
        result = session.execute(sql, params)
        rows = [dict(r._mapping) for r in result]
        return _rows_to_dataframe(rows, INTERACTIONS_DATAFRAME_COLUMNS)
    finally:
        session.close()


def _get_nba_df_from_db(
    user_id: str,
    tenant_id: str,
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    from sqlalchemy import text

    from libs.database.sync_session import SyncSessionLocal

    session = SyncSessionLocal()
    try:
        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return _empty_dataframe(NBA_DATAFRAME_COLUMNS)
        persona_code = _normalize_persona(persona)
        if persona_code != DEFAULT_PERSONA:
            return _empty_dataframe(NBA_DATAFRAME_COLUMNS)
        sql = text(
            """
            SELECT
                COALESCE(n.source_hcp_id, n.source_site_id, h.source_hcp_id, s.source_site_id) AS mdm_id,
                COALESCE(n.source_persona_id, alert_user.provider_user_id) AS unix_id,
                n.action_taken,
                n.published_date,
                n.channel,
                n.dismissed_reasons,
                n.alert_program_name,
                COALESCE(n.source_product_name, pr.brand_name) AS product_brand_name,
                n.reason_text,
                n.call_objective,
                n.is_urgent,
                n.priority,
                n.score,
                n.expiry_date
            FROM public.hcp_nba_alerts n
            LEFT JOIN public.hcp h
                ON h.hcp_id = n.hcp_id
            LEFT JOIN public.site s
                ON s.site_id = n.site_id
            LEFT JOIN public.users alert_user
                ON alert_user.id = n.user_id
            LEFT JOIN public.product pr
                ON pr.product_id = n.product_id
            WHERE n.tenant_id = :tenant_id
              AND COALESCE(n.source_persona_id, alert_user.provider_user_id) = :user_id
              AND (
                  :persona IS NULL
                  OR EXISTS (
                      SELECT 1
                      FROM public.users u
                      JOIN public.persona_mapping pm
                        ON pm.tenant_id = u.tenant_id
                       AND pm.user_id = u.id
                      JOIN public.personas p
                        ON p.id = pm.persona_id
                      WHERE u.tenant_id = :tenant_id
                        AND u.provider_user_id = :user_id
                        AND LOWER(p.persona_code) = :persona
                  )
              )
            """
            + (" LIMIT :limit" if limit is not None else "")
        )
        params = {
            "tenant_id": tenant_uuid,
            "user_id": user_id,
            "persona": persona_code,
        }
        if limit is not None:
            params["limit"] = int(limit)
        result = session.execute(sql, params)
        rows = [dict(r._mapping) for r in result]
        return _rows_to_dataframe(rows, NBA_DATAFRAME_COLUMNS)
    finally:
        session.close()


def _get_publications_df_from_db(
    user_id: str,
    tenant_id: str,
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    from sqlalchemy import text

    from libs.database.sync_session import SyncSessionLocal

    session = SyncSessionLocal()
    try:
        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return _empty_dataframe(PUBLICATIONS_DATAFRAME_COLUMNS)
        tenant_wide_access = _has_tenant_wide_structured_access(persona)
        eco_names = []
        if not tenant_wide_access:
            _, eco_names = _resolve_persona_ecosystems(
                user_id, tenant_id, session, tenant_uuid=tenant_uuid, persona=persona
            )
            if not eco_names:
                return _empty_dataframe(PUBLICATIONS_DATAFRAME_COLUMNS)
        persona_code = _structured_row_persona(persona)

        sql = text(
            """
            WITH scoped_hcps AS (
                SELECT DISTINCT ON (h.source_hcp_id)
                    h.hcp_id AS scoped_hcp_id,
                    h.source_hcp_id,
                    h.full_name,
                    h.primary_specialty
                FROM public.hcp h
                WHERE h.tenant_id = :tenant_id
                  AND h.source_hcp_id IS NOT NULL
                  {ecosystem_filter}
                  AND COALESCE(
                      (
                          SELECT LOWER(hcp_persona.persona_code)
                          FROM public.personas hcp_persona
                          WHERE hcp_persona.id = h.persona_id
                            AND hcp_persona.tenant_id = h.tenant_id
                      ),
                      'tam'
                  ) = :persona
                ORDER BY h.source_hcp_id, h.full_name NULLS LAST, h.hcp_id
            ),
            publication_rows AS (
            SELECT
                scoped_hcp.source_hcp_id AS hcp_id,
                scoped_hcp.full_name AS hcp_name,
                primary_site.site_name AS hcp_site,
                scoped_hcp.primary_specialty AS hcp_specialty,
                p.publication_id_external AS pmid,
                p.publication_title AS title,
                pa.authors::TEXT AS authors,
                pa.mesh_terms::TEXT AS mesh_terms,
                p.journal_name AS journal,
                p.publication_date AS pub_date,
                p.pub_url,
                pa.doi,
                pa.doi_url,
                pa.publication_url,
                pa.pmc_id,
                pa.pdf_indexed,
                p.is_verified_by_hcp,
                EXISTS (
                    SELECT 1
                    FROM unnest(string_to_array(COALESCE(UPPER(p.topic), ''), ',')) AS topic_label(label)
                    WHERE BTRIM(topic_label.label) = 'LUPUS_NEPHRITIS'
                ) AS is_lupus_nephritis,
                EXISTS (
                    SELECT 1
                    FROM unnest(string_to_array(COALESCE(UPPER(p.topic), ''), ',')) AS topic_label(label)
                    WHERE BTRIM(topic_label.label) = 'IMMUNOLOGY'
                ) AS is_immunology,
                EXISTS (
                    SELECT 1
                    FROM unnest(string_to_array(COALESCE(UPPER(p.topic), ''), ',')) AS topic_label(label)
                    WHERE BTRIM(topic_label.label) = 'RHEUMATOLOGY'
                ) AS is_rheumatology,
                EXISTS (
                    SELECT 1
                    FROM unnest(string_to_array(COALESCE(UPPER(p.topic), ''), ',')) AS topic_label(label)
                    WHERE BTRIM(topic_label.label) = 'NEPHROLOGY'
                ) AS is_nephrology,
                COALESCE(p.is_clinical_trial, FALSE) AS is_clinical_trial,
                p.nct_id,
                p.trial_sponsor,
                p.trial_phase,
                p.trial_url,
                p.total_coauthors,
                ROW_NUMBER() OVER (
                    PARTITION BY
                        scoped_hcp.source_hcp_id,
                        COALESCE(p.publication_id_external, p.hcp_publication_id::TEXT)
                    ORDER BY p.publication_date DESC NULLS LAST, p.hcp_publication_id
                ) AS dedupe_rank
            FROM scoped_hcps scoped_hcp
            JOIN public.hcp publication_hcp
                ON publication_hcp.tenant_id = :tenant_id
               AND publication_hcp.source_hcp_id = scoped_hcp.source_hcp_id
            JOIN public.hcp_publication p
                ON p.hcp_id = publication_hcp.hcp_id
               AND p.tenant_id = publication_hcp.tenant_id
            LEFT JOIN public.pubmed_articles pa
                ON pa.pmid = p.publication_id_external
            LEFT JOIN LATERAL (
                SELECT s.site_name
                FROM public.hcp_affiliation af
                JOIN public.site s
                    ON s.site_id = af.site_id
                WHERE af.hcp_id = scoped_hcp.scoped_hcp_id
                  AND af.is_primary IS TRUE
                ORDER BY s.site_name NULLS LAST
                LIMIT 1
            ) primary_site ON TRUE
            )
            SELECT
                hcp_id,
                hcp_name,
                hcp_site,
                hcp_specialty,
                pmid,
                title,
                authors,
                mesh_terms,
                journal,
                pub_date,
                pub_url,
                doi,
                doi_url,
                publication_url,
                pmc_id,
                pdf_indexed,
                is_verified_by_hcp,
                is_lupus_nephritis,
                is_immunology,
                is_rheumatology,
                is_nephrology,
                is_clinical_trial,
                nct_id,
                trial_sponsor,
                trial_phase,
                trial_url,
                total_coauthors
            FROM publication_rows
            WHERE dedupe_rank = 1
            ORDER BY pub_date DESC NULLS LAST, pmid
            """.format(
                ecosystem_filter=(
                    ""
                    if tenant_wide_access
                    else "AND h.ecosystem_name = ANY(:eco_names)"
                )
            )
            + (" LIMIT :limit" if limit is not None else "")
        )
        params = {
            "tenant_id": tenant_uuid,
            "persona": persona_code,
        }
        if not tenant_wide_access:
            params["eco_names"] = eco_names
        if limit is not None:
            params["limit"] = int(limit)
        result = session.execute(sql, params)
        rows = [dict(r._mapping) for r in result]
        return _rows_to_dataframe(rows, PUBLICATIONS_DATAFRAME_COLUMNS)
    finally:
        session.close()


def _get_sales_df_from_db(
    user_id: str,
    tenant_id: str,
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    from sqlalchemy import text

    from libs.database.sync_session import SyncSessionLocal

    session = SyncSessionLocal()
    try:
        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return _empty_dataframe(SALES_DATAFRAME_COLUMNS)
        persona_code = _normalize_persona(persona)
        if persona_code not in {DEFAULT_PERSONA, TLL_PERSONA}:
            return _empty_dataframe(SALES_DATAFRAME_COLUMNS)
        tenant_wide_access = _has_tenant_wide_structured_access(persona)
        eco_names = []
        if not tenant_wide_access:
            _, eco_names = _resolve_persona_ecosystems(
                user_id, tenant_id, session, tenant_uuid=tenant_uuid, persona=persona
            )
            if not eco_names:
                return _empty_dataframe(SALES_DATAFRAME_COLUMNS)

        sql = text(
            """
            WITH filtered_sites AS (
                SELECT s.site_id
                FROM public.site s
                WHERE s.tenant_id = :tenant_id
                  {ecosystem_filter}
                  AND COALESCE(s.is_corporate_parent, FALSE) = FALSE
                  AND COALESCE(
                      (
                          SELECT LOWER(site_persona.persona_code)
                          FROM public.personas site_persona
                          WHERE site_persona.id = s.persona_id
                            AND site_persona.tenant_id = s.tenant_id
                      ),
                      'tam'
                  ) = 'tam'
            )
            SELECT
                s.source_site_id AS site_mdm_id,
                pr.brand_name AS product_brand_name,
                CAST(TO_CHAR(sm.snapshot_month, 'YYYYMM') AS INTEGER) AS date_year_month,
                sm.product_qty,
                sm.monthly_product_share,
                sm.monthly_adv_therapy_share
            FROM public.site_metrics sm
            JOIN public.site s
                ON s.site_id = sm.site_id
            JOIN public.product pr
                ON pr.product_id = sm.product_id
            WHERE s.tenant_id = :tenant_id
              AND s.site_id = ANY(ARRAY(SELECT site_id FROM filtered_sites))
              AND sm.metric_name IS NULL
            ORDER BY sm.snapshot_month DESC
            """.format(
                ecosystem_filter=(
                    ""
                    if tenant_wide_access
                    else "AND s.ecosystem_name = ANY(:eco_names)"
                )
            )
            + (" LIMIT :limit" if limit is not None else "")
        )
        params = {"tenant_id": tenant_uuid}
        if not tenant_wide_access:
            params["eco_names"] = eco_names
        if limit is not None:
            params["limit"] = int(limit)
        result = session.execute(sql, params)
        rows = [dict(r._mapping) for r in result]
        return _rows_to_dataframe(rows, SALES_DATAFRAME_COLUMNS)
    finally:
        session.close()


def _get_tam_df_from_db(
    user_id: str,
    tenant_id: str,
    limit: Optional[int] = None,
    persona: Optional[str] = None,
) -> pd.DataFrame:
    from sqlalchemy import text

    from libs.database.sync_session import SyncSessionLocal

    session = SyncSessionLocal()
    try:
        tenant_uuid = get_tenant_id_by_name(tenant_id)
        if not tenant_uuid:
            return _empty_dataframe(TAM_DATAFRAME_COLUMNS)
        persona_code = _normalize_persona(persona)
        sql = text(
            """
            SELECT
                u.provider_user_id AS unix_id,
                u.first_name,
                u.last_name,
                tam.assignment_start_date,
                tam.assignment_end_date,
                tam.ecosystem_code,
                tam.ecosystem_name,
                pm.product AS product_brand_name,
                pm.ta AS therapeutic_area_description
            FROM public.users u
            JOIN public.persona_mapping pm
                ON pm.tenant_id = u.tenant_id
               AND pm.user_id = u.id
            JOIN public.personas p
                ON p.id = pm.persona_id
            LEFT JOIN LATERAL unnest(
                COALESCE(pm.assignment_start_date, ARRAY[]::DATE[]),
                COALESCE(pm.assignment_end_date, ARRAY[]::DATE[]),
                COALESCE(pm.ecosystem_code, ARRAY[]::VARCHAR[]),
                COALESCE(pm.ecosystem_name, ARRAY[]::VARCHAR[])
            ) AS tam(
                assignment_start_date,
                assignment_end_date,
                ecosystem_code,
                ecosystem_name
            ) ON TRUE
            WHERE u.tenant_id = :tenant_id
              AND u.provider_user_id = :user_id
              AND LOWER(p.persona_code) = :persona
            """
            + (" LIMIT :limit" if limit is not None else "")
        )
        params = {"tenant_id": tenant_uuid, "user_id": user_id, "persona": persona_code}
        if limit is not None:
            params["limit"] = int(limit)
        result = session.execute(sql, params)
        rows = [dict(r._mapping) for r in result]
        return _rows_to_dataframe(rows, TAM_DATAFRAME_COLUMNS)
    finally:
        session.close()
