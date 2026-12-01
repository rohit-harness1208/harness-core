"""HCP directory v1: HCP and site lists, details, specialties and CRM
interaction history for a field user's territory.

Copied from ``hcp_directory/services/hcp_service.py``. Changes: the tenant is the
deployment's data tenant (``tenant_key()``), read when used instead of at
import (for the persona lookup and the Crm Link reads, never a fixed client
name); the structured HCP reads go through
``HcpStructuredRepository`` in one transaction. The client user seeder
(``libs.tenant_configs.<client>.user_seeder``) and the client data queries
(``libs.structured_data``) are still the old code until the client packs and
the data plane move.
"""

import asyncio
from datetime import date, datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from libs.data_models.hcp.hcp_models import (
    HCPAdditionalDetails,
    HCPAttributes,
    HCPDetailResponse,
    HCPInteractionHistoryEntry,
    HCPInteractionHistoryItem,
    HCPListItem,
    HCPPublicationListItem,
    HCPPublicationSummary,
    HCPSiteInfo,
    HCPCrmFocusArea,
    HCPCrmLinkData,
    HCPCrmMedicalEvent,
    SiteCorpInfo,
    SiteDetailResponse,
    SiteListItem,
    SiteMetrics,
    SitePublicationSummary,
)
from libs.integrations.crm_s3_reader import (
    read_crm_all_hcp_interaction_history,
    read_crm_all_latest_interaction_dates,
)
from libs.logging.logging import get_logger

from control_plane.database.engine import transaction
from control_plane.features.field_insights.repositories.hcp_structured import (
    HcpStructuredRepository,
)
from control_plane.tenancy import tenant_key

logger = get_logger(__name__)


_LIST_COLUMN_MAP = {
    "hcp_mdm_id": "hcp_mdm_id",
    "hcp_name": "hcp_name",
    "hcp_first_name": "hcp_first_name",
    "hcp_last_name": "hcp_last_name",
    "primary_phyn_spcl_desc": "primary_specialty",
    "site_name": "site_name",
}

_SEARCH_COLUMNS = ["hcp_name", "primary_phyn_spcl_desc", "site_name"]

_LIST_SORT_MAP = {
    "hcp_name": "hcp_name",
    "hcp_first_name": "hcp_first_name",
    "hcp_last_name": "hcp_last_name",
    "primary_specialty": "primary_phyn_spcl_desc",
    "site_name": "site_name",
    "last_interaction_date": "last_interaction_date",
}

_LIST_STR_FIELDS = {
    "primary_specialty",
    "site_name",
    "hcp_name",
    "hcp_first_name",
    "hcp_last_name",
}


def _safe_val(value: Any, as_str: bool = False) -> Any:
    """Convert pandas NaN/NaT to None and coerce numpy types to native Python."""
    if pd.isna(value):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if as_str:
        return str(value)
    return value


def _safe_str(value: Any) -> str:
    """Return a native string; NaN / None becomes empty string."""
    if pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _safe_int(value: Any) -> Optional[int]:
    """Return a native int; NaN / None becomes None."""
    if pd.isna(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _extract_list_row(row: pd.Series, column_map: dict) -> dict:
    """Pull values from a DataFrame row using a column map for list items."""
    result: dict = {}
    for src_col, dest_field in column_map.items():
        if src_col in row.index:
            result[dest_field] = _safe_val(
                row[src_col], as_str=dest_field in _LIST_STR_FIELDS
            )
        else:
            result[dest_field] = None
    return result


def _get_gdp_flag(dim_site: Optional[pd.DataFrame], site_mdm_id: Any) -> str:
    """Look up the client discount-program eligibility flag from dim_site."""
    if dim_site is None or pd.isna(site_mdm_id):
        return ""
    site_row = dim_site[dim_site["site_mdm_id"] == int(site_mdm_id)]
    if (
        site_row.empty
        or "genentech_discount_program_eligible_flag" not in site_row.columns
    ):
        return ""
    flag = site_row["genentech_discount_program_eligible_flag"].values[0]
    return _safe_str(flag)


def _collect_drivers(row: pd.Series) -> List[str]:
    drivers: List[str] = []
    for col in ("top_1_driver", "top_2_driver"):
        val = _safe_str(row.get(col))
        if val:
            drivers.append(val)
    return drivers


def _collect_barriers(row: pd.Series) -> List[str]:
    barriers: List[str] = []
    for col in ("top_1_barrier", "top_2_barrier"):
        val = _safe_str(row.get(col))
        if val:
            barriers.append(val)
    return barriers


def _normalize_identifier(value: Any) -> Optional[str]:
    if value is None:
        return None

    normalized = str(value).strip()
    if not normalized or normalized.lower() in {"none", "null", "nan"}:
        return None

    if normalized.endswith(".0") and normalized[:-2].isdigit():
        return normalized[:-2]

    return normalized


def _safe_json_value(value: Any) -> Any:
    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    return value


def _resolve_selected_user_persona(provider_user_id: Optional[str]) -> str:
    """Resolve the selected field user's persona from persona_mapping."""
    if not provider_user_id:
        return "tam"

    from libs.tenant_configs.gene.user_seeder import get_gene_selected_user_context

    return get_gene_selected_user_context(tenant_key(), provider_user_id).persona


def _to_optional_bool(value: Any) -> Optional[bool]:
    normalized = _safe_json_value(value)
    if normalized is None:
        return None

    if isinstance(normalized, bool):
        return normalized

    if isinstance(normalized, (int, float)):
        return bool(normalized)

    if isinstance(normalized, str):
        lowered = normalized.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False

    return bool(normalized)


def _unique_non_empty_values(series: pd.Series) -> List[Any]:
    values: List[Any] = []
    for value in series:
        normalized = _safe_json_value(value)
        if normalized in (None, ""):
            continue
        if normalized not in values:
            values.append(normalized)
    return values


def _first_non_empty_value(series: pd.Series) -> Any:
    values = _unique_non_empty_values(series)
    return values[0] if values else None


def _build_interaction_id(row: pd.Series) -> Optional[str]:
    for column in (
        "crm_parent_call_id",
        "crm_call_id",
        "crm_call_detail_id",
        "crm_call_discussion_id",
    ):
        value = _normalize_identifier(row.get(column))
        if value:
            return value
    return None


def _dedupe_entries(entries: List[dict]) -> List[dict]:
    deduped: List[dict] = []
    seen: set[tuple] = set()

    for entry in entries:
        key = tuple(sorted(entry.items()))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(entry)

    return deduped


def _build_crm_link_data(
    focus_rows: List[dict],
    medical_event_rows: List[dict],
) -> HCPCrmLinkData:
    return HCPCrmLinkData(
        focus_areas=[
            HCPCrmFocusArea(
                focus_name=_safe_str(row.get("focus_name")),
                se_id=_safe_str(row.get("se_id")) or None,
                source_system=_safe_str(row.get("source_system")) or None,
            )
            for row in focus_rows
        ],
        medical_events=[
            HCPCrmMedicalEvent(
                event_name=_safe_str(row.get("event_name")),
                event_start_date=_safe_str(row.get("event_start_date")) or None,
                event_end_date=_safe_str(row.get("event_end_date")) or None,
                event_type=_safe_str(row.get("event_type")) or None,
                event_country=_safe_str(row.get("event_country")) or None,
                event_city=_safe_str(row.get("event_city")) or None,
                position=_safe_str(row.get("position")) or None,
                talk_title=_safe_str(row.get("talk_title")) or None,
                talk_title_translation=_safe_str(row.get("talk_title_translation"))
                or None,
                source_event_id=_safe_str(row.get("source_event_id")) or None,
                source_system=_safe_str(row.get("source_system")) or None,
            )
            for row in medical_event_rows
        ],
    )


def _get_crm_link_data_for_hcp(hcp_mdm_id: int) -> HCPCrmLinkData:
    try:
        tenant_id = tenant_key()
        source_hcp_id = str(hcp_mdm_id)
        with transaction() as db:
            repo = HcpStructuredRepository(db)
            focus_rows = repo.get_hcp_focus_areas_by_source_ids(
                [source_hcp_id],
                tenant_id=tenant_id,
                limit=500,
            )
        with transaction() as db:
            medical_event_rows = HcpStructuredRepository(db).get_hcp_medical_events(
                source_hcp_ids=[source_hcp_id],
                tenant_id=tenant_id,
                limit=500,
            )
        return _build_crm_link_data(focus_rows, medical_event_rows)
    except Exception as exc:
        logger.warning("Failed to load Crm Link HCP directory data: %s", exc)
        return HCPCrmLinkData()


class HCPService:
    @staticmethod
    def get_specialties(
        provider_user_id: Optional[str],
        view_scope: str = "region",
    ) -> List[str]:
        if not provider_user_id:
            return []

        from libs.structured_data.queries import list_specialties_for_tam

        persona = _resolve_selected_user_persona(provider_user_id)
        return list_specialties_for_tam(
            provider_user_id,
            persona=persona,
            territory_scope=view_scope,
            raise_on_error=True,
        )

    @staticmethod
    def get_all_hcps(
        provider_user_id: Optional[str],
        page: int = 1,
        limit: int = 20,
        search: Optional[str] = None,
        specialty: Optional[str] = None,
        sort_by: str = "last_interaction_date",
        sort_order: str = "desc",
        view_scope: str = "region",
    ) -> Dict[str, Any]:
        if not provider_user_id:
            logger.warning("No provider_user_id on user; returning empty HCP list")
            return {"data": [], "total": 0, "page": page, "limit": limit, "pages": 1}

        persona = _resolve_selected_user_persona(provider_user_id)
        return _get_all_hcps_from_db(
            provider_user_id,
            page=page,
            limit=limit,
            search=search,
            specialty=specialty,
            sort_by=sort_by,
            sort_order=sort_order,
            persona=persona,
            territory_scope=view_scope,
        )

    @staticmethod
    def get_hcp_by_id(
        provider_user_id: Optional[str],
        hcp_mdm_id: int,
        view_scope: str = "region",
    ) -> Optional[HCPDetailResponse]:
        if not provider_user_id:
            logger.warning("No provider_user_id on user; cannot verify territory")
            return None

        persona = _resolve_selected_user_persona(provider_user_id)
        return _get_hcp_by_id_from_db(provider_user_id, hcp_mdm_id, persona, view_scope)

    @staticmethod
    async def get_interaction_history(
        provider_user_id: Optional[str],
        hcp_mdm_id: Optional[int] = None,
        site_mdm_id: Optional[int] = None,
        view_scope: str = "region",
    ) -> List[dict]:
        if not provider_user_id:
            logger.warning(
                "No provider_user_id provided; returning empty interaction history"
            )
            return []

        if (hcp_mdm_id is None) == (site_mdm_id is None):
            raise ValueError("Exactly one of hcp_mdm_id or site_mdm_id is required")

        persona = _resolve_selected_user_persona(provider_user_id)
        visible_personas = ["msl"] if persona == "msl" else ["tam"]

        if site_mdm_id is not None:
            from libs.structured_data.queries import get_site_card_interactions

            structured_rows = await asyncio.to_thread(
                get_site_card_interactions,
                provider_user_id,
                site_mdm_id,
                persona=persona,
                visible_personas=visible_personas,
                territory_scope=view_scope,
                raise_on_error=True,
            )
            interaction_df = pd.DataFrame(structured_rows)
        else:
            interaction_df = await asyncio.to_thread(
                read_crm_all_hcp_interaction_history,
                hcp_mdm_id,
            )
            if persona == "msl":
                from libs.structured_data.queries import get_hcp_card_interactions

                structured_rows = await asyncio.to_thread(
                    get_hcp_card_interactions,
                    provider_user_id,
                    hcp_mdm_id,
                    persona=persona,
                    visible_personas=visible_personas,
                    territory_scope=view_scope,
                    raise_on_error=True,
                )
                if structured_rows:
                    structured_df = pd.DataFrame(structured_rows)
                    interaction_df = (
                        structured_df
                        if interaction_df.empty
                        else pd.concat(
                            [interaction_df, structured_df], ignore_index=True
                        )
                    )

            if persona != "msl" and interaction_df.empty:
                from libs.structured_data.queries import get_hcp_card_interactions

                structured_rows = await asyncio.to_thread(
                    get_hcp_card_interactions,
                    provider_user_id,
                    hcp_mdm_id,
                    persona=persona,
                    visible_personas=visible_personas,
                    territory_scope=view_scope,
                    raise_on_error=True,
                )
                structured_df = pd.DataFrame(structured_rows)
                interaction_df = (
                    structured_df
                    if interaction_df.empty
                    else pd.concat([interaction_df, structured_df], ignore_index=True)
                )

        if interaction_df.empty:
            return []

        interaction_df = interaction_df.copy()
        interaction_df["interaction_id"] = interaction_df.apply(
            _build_interaction_id,
            axis=1,
        )
        interaction_df = interaction_df[interaction_df["interaction_id"].notna()]
        if interaction_df.empty:
            return []

        if "crm_call_datetime" in interaction_df.columns:
            interaction_df["crm_call_datetime_sort"] = pd.to_datetime(
                interaction_df["crm_call_datetime"], errors="coerce", utc=True
            )
        else:
            interaction_df["crm_call_datetime_sort"] = pd.NaT

        if "call_date" in interaction_df.columns:
            interaction_df["call_date_sort"] = pd.to_datetime(
                interaction_df["call_date"], errors="coerce"
            )
        else:
            interaction_df["call_date_sort"] = pd.NaT

        interaction_df = interaction_df.sort_values(
            by=["crm_call_datetime_sort", "call_date_sort"],
            ascending=False,
            na_position="last",
        )

        interactions: List[dict] = []
        for interaction_id, group in interaction_df.groupby(
            "interaction_id", sort=False
        ):
            entry_dicts = _dedupe_entries(
                [
                    HCPInteractionHistoryEntry(
                        crm_call_detail_id=_normalize_identifier(
                            row.get("crm_call_detail_id")
                        ),
                        crm_call_discussion_id=_normalize_identifier(
                            row.get("crm_call_discussion_id")
                        ),
                        crm_call_notes=_safe_json_value(row.get("crm_call_notes")),
                        crm_call_topic=_safe_json_value(row.get("crm_call_topic")),
                        crm_gt_area_of_focus=_safe_json_value(
                            row.get("crm_gt_area_of_focus")
                        ),
                        crm_gt_tam_discussion_topics=_safe_json_value(
                            row.get("crm_gt_tam_discussion_topics")
                        ),
                        crm_product_name=_safe_json_value(row.get("crm_product_name")),
                        crm_product_indication=_safe_json_value(
                            row.get("crm_product_indication")
                        ),
                    ).model_dump()
                    for _, row in group.iterrows()
                ]
            )

            interaction = HCPInteractionHistoryItem(
                interaction_id=interaction_id,
                session_id=_first_non_empty_value(group["extracted_session_id"])
                if "extracted_session_id" in group
                else None,
                is_harness_logged=bool(
                    _first_non_empty_value(group["call_gt_external_id"])
                )
                if "call_gt_external_id" in group
                else False,
                crm_call_id=_first_non_empty_value(group["crm_call_id"])
                if "crm_call_id" in group
                else None,
                crm_parent_call_id=_first_non_empty_value(group["crm_parent_call_id"])
                if "crm_parent_call_id" in group
                else None,
                crm_call_name=_first_non_empty_value(group["crm_call_name"])
                if "crm_call_name" in group
                else None,
                hcp_mdm_id=_normalize_identifier(
                    _first_non_empty_value(group["mdm_id"])
                )
                if "mdm_id" in group
                else None,
                hcp_name=_first_non_empty_value(group["crm_account_name"])
                if "crm_account_name" in group
                else None,
                crm_call_datetime=_first_non_empty_value(group["crm_call_datetime"])
                if "crm_call_datetime" in group
                else None,
                call_date=_first_non_empty_value(group["call_date"])
                if "call_date" in group
                else None,
                crm_call_status=_first_non_empty_value(group["crm_call_status"])
                if "crm_call_status" in group
                else None,
                crm_user_id=_first_non_empty_value(group["crm_user_id"])
                if "crm_user_id" in group
                else None,
                crm_user_name=_first_non_empty_value(group["crm_user_name"])
                if "crm_user_name" in group
                else None,
                crm_position_name=_first_non_empty_value(group["crm_position_name"])
                if "crm_position_name" in group
                else None,
                crm_field_force_name=_first_non_empty_value(
                    group["crm_field_force_name"]
                )
                if "crm_field_force_name" in group
                else None,
                crm_ecosystem_code=_first_non_empty_value(group["crm_ecosystem_code"])
                if "crm_ecosystem_code" in group
                else None,
                crm_ecosystem_name=_first_non_empty_value(group["crm_ecosystem_name"])
                if "crm_ecosystem_name" in group
                else None,
                crm_flag_person_account=_to_optional_bool(
                    _first_non_empty_value(group["crm_flag_person_account"])
                )
                if "crm_flag_person_account" in group
                else None,
                therapeutic_area=_first_non_empty_value(group["therapeutic_area"])
                if "therapeutic_area" in group
                else None,
                call_gt_external_id=_first_non_empty_value(group["call_gt_external_id"])
                if "call_gt_external_id" in group
                else None,
                crm_products=_unique_non_empty_values(group["crm_product_name"])
                if "crm_product_name" in group
                else [],
                crm_product_indications=_unique_non_empty_values(
                    group["crm_product_indication"]
                )
                if "crm_product_indication" in group
                else [],
                crm_call_topics=_unique_non_empty_values(group["crm_call_topic"])
                if "crm_call_topic" in group
                else [],
                crm_gt_areas_of_focus=_unique_non_empty_values(
                    group["crm_gt_area_of_focus"]
                )
                if "crm_gt_area_of_focus" in group
                else [],
                crm_gt_tam_discussion_topics=_unique_non_empty_values(
                    group["crm_gt_tam_discussion_topics"]
                )
                if "crm_gt_tam_discussion_topics" in group
                else [],
                crm_call_notes=_unique_non_empty_values(group["crm_call_notes"])
                if "crm_call_notes" in group
                else [],
                row_count=len(entry_dicts),
                entries=[HCPInteractionHistoryEntry(**entry) for entry in entry_dicts],
            )
            interactions.append(interaction.model_dump())

        return interactions

    @staticmethod
    def get_all_sites(
        provider_user_id: Optional[str],
        page: int = 1,
        limit: int = 20,
        search: Optional[str] = None,
        sort_by: str = "site_name",
        sort_order: str = "asc",
        view_scope: str = "region",
    ) -> Dict[str, Any]:
        if not provider_user_id:
            logger.warning("No provider_user_id on user; returning empty site list")
            return {"data": [], "total": 0, "page": page, "limit": limit, "pages": 1}

        persona = _resolve_selected_user_persona(provider_user_id)
        return _get_all_sites_from_db(
            provider_user_id,
            page=page,
            limit=limit,
            search=search,
            sort_by=sort_by,
            sort_order=sort_order,
            persona=persona,
            territory_scope=view_scope,
        )

    @staticmethod
    def get_site_by_id(
        provider_user_id: Optional[str],
        site_mdm_id: int,
        view_scope: str = "region",
    ) -> Optional[SiteDetailResponse]:
        if not provider_user_id:
            logger.warning("No provider_user_id on user; cannot look up site")
            return None

        persona = _resolve_selected_user_persona(provider_user_id)
        return _get_site_by_id_from_db(
            provider_user_id, site_mdm_id, persona, view_scope
        )


# ---------------------------------------------------------------------------
# DB-backed helpers
#
# These source rows from the structured-data queries module and keep response
# models (HCPListItem, HCPDetailResponse, SiteListItem, SiteDetailResponse)
# stable for callers.
# ---------------------------------------------------------------------------


def _build_hcp_list_item_from_db_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Map a DB row dict to the HCPListItem shape (mirrors `_extract_list_row`)."""
    item: Dict[str, Any] = {}
    for src_col, dest_field in _LIST_COLUMN_MAP.items():
        raw = row.get(src_col)
        item[dest_field] = _safe_val(raw, as_str=dest_field in _LIST_STR_FIELDS)
    # MSL-only metric: a real count on MSL rows, None for TAM (which never
    # carries the column).
    item["publication_count"] = _safe_int(row.get("publication_count"))
    return item


def _attach_last_interaction_dates(
    rows: List[Dict[str, Any]], latest_dates: Dict[str, Any]
) -> None:
    """Enrich each row in place with a `last_interaction_date` key."""
    for row in rows:
        key = _normalize_identifier(row.get("hcp_mdm_id"))
        row["last_interaction_date"] = latest_dates.get(key) if key else None


def _is_later_interaction_date(candidate: Any, existing: Any) -> bool:
    if existing is None:
        return candidate is not None
    candidate_dt = pd.to_datetime(candidate, errors="coerce", utc=True)
    existing_dt = pd.to_datetime(existing, errors="coerce", utc=True)
    if pd.isna(candidate_dt):
        return False
    if pd.isna(existing_dt):
        return True
    return candidate_dt > existing_dt


def _merge_structured_latest_interaction_dates(
    latest_dates: Dict[str, Any],
    *,
    provider_user_id: str,
    persona: str,
    rows: List[Dict[str, Any]],
    territory_scope: str = "region",
) -> None:
    if persona != "msl" or not rows:
        return

    from libs.structured_data.queries import get_hcp_card_latest_interaction_dates

    structured_dates = get_hcp_card_latest_interaction_dates(
        provider_user_id,
        [row.get("hcp_mdm_id") for row in rows],
        persona=persona,
        visible_personas=["msl"],
        territory_scope=territory_scope,
        raise_on_error=True,
    )
    for hcp_mdm_id, latest_date in structured_dates.items():
        if _is_later_interaction_date(latest_date, latest_dates.get(hcp_mdm_id)):
            latest_dates[hcp_mdm_id] = latest_date


def _get_all_hcps_from_db(
    provider_user_id: str,
    page: int,
    limit: int,
    search: Optional[str],
    specialty: Optional[str],
    sort_by: str,
    sort_order: str,
    persona: str,
    territory_scope: str = "region",
) -> Dict[str, Any]:
    """DB path for `HCPService.get_all_hcps`.

    When sorted by `last_interaction_date` (not a DB column), all aligned HCPs
    are fetched and the merge/sort/paginate happens in-service. Otherwise
    SQL-side pagination is used and the CRM-backed
    `last_interaction_date` is merged on only the returned page.
    """
    from libs.structured_data.queries import list_hcps_for_tam

    latest_dates = read_crm_all_latest_interaction_dates()

    if sort_by == "last_interaction_date":
        rows, _ = list_hcps_for_tam(
            provider_user_id,
            limit=None,
            search=search,
            specialty=specialty,
            sort_by="hcp_name",
            sort_order="asc",
            persona=persona,
            territory_scope=territory_scope,
            raise_on_error=True,
        )
        _merge_structured_latest_interaction_dates(
            latest_dates,
            provider_user_id=provider_user_id,
            persona=persona,
            rows=rows,
            territory_scope=territory_scope,
        )
        _attach_last_interaction_dates(rows, latest_dates)
        ascending = sort_order.lower() != "desc"
        # Always put None/NaT dates at the end, regardless of sort direction,
        # A single `sort(reverse=not ascending)` on a composite key would flip
        # None entries to the front in descending mode.
        has_date = [r for r in rows if r.get("last_interaction_date") is not None]
        no_date = [r for r in rows if r.get("last_interaction_date") is None]
        has_date.sort(
            key=lambda r: r["last_interaction_date"],
            reverse=not ascending,
        )
        rows = has_date + no_date
        total = len(rows)
        start = max(0, (int(page) - 1) * int(limit))
        page_rows = rows[start : start + limit]
    else:
        page_rows, total = list_hcps_for_tam(
            provider_user_id,
            page=page,
            limit=limit,
            search=search,
            specialty=specialty,
            sort_by=sort_by,
            sort_order=sort_order,
            persona=persona,
            territory_scope=territory_scope,
            raise_on_error=True,
        )
        _merge_structured_latest_interaction_dates(
            latest_dates,
            provider_user_id=provider_user_id,
            persona=persona,
            rows=page_rows,
            territory_scope=territory_scope,
        )
        _attach_last_interaction_dates(page_rows, latest_dates)

    items: List[dict] = []
    for row in page_rows:
        item = _build_hcp_list_item_from_db_row(row)
        item["last_interaction_date"] = _safe_val(row.get("last_interaction_date"))
        items.append(HCPListItem(**item).model_dump())

    return {
        "data": items,
        "total": total,
        "page": page,
        "limit": limit,
        "pages": (total + limit - 1) // limit if total > 0 else 1,
    }


def _get_hcp_by_id_from_db(
    provider_user_id: str,
    hcp_mdm_id: int,
    persona: str,
    territory_scope: str = "region",
) -> Optional[HCPDetailResponse]:
    from libs.structured_data.queries import (
        get_hcp_card_interactions,
        get_hcp_detail,
        get_hcp_publication_summary,
        get_hcp_recent_publications,
    )

    row = get_hcp_detail(
        provider_user_id,
        hcp_mdm_id,
        persona=persona,
        territory_scope=territory_scope,
        raise_on_error=True,
    )
    if row is None:
        return None

    publication_summary: Optional[HCPPublicationSummary] = None
    if persona == "msl":
        pub_row = get_hcp_publication_summary(
            provider_user_id,
            hcp_mdm_id,
            persona=persona,
            territory_scope=territory_scope,
            raise_on_error=True,
        )
        if pub_row is not None:
            recent_rows = get_hcp_recent_publications(
                provider_user_id,
                hcp_mdm_id,
                persona=persona,
                territory_scope=territory_scope,
                raise_on_error=True,
            )
            publication_summary = HCPPublicationSummary(
                total_publications=_safe_int(pub_row.get("total_publications")),
                lupus_nephritis_publications=_safe_int(
                    pub_row.get("lupus_nephritis_publications")
                ),
                clinical_trial_publications=_safe_int(
                    pub_row.get("clinical_trial_publications")
                ),
                latest_publication_date=_safe_str(
                    pub_row.get("latest_publication_date")
                ),
                latest_publication_title=_safe_str(
                    pub_row.get("latest_publication_title")
                ),
                latest_publication_journal=_safe_str(
                    pub_row.get("latest_publication_journal")
                ),
                recent_publications=[
                    HCPPublicationListItem(
                        publication_title=_safe_str(row.get("publication_title")),
                        publication_date=_safe_str(row.get("publication_date")) or None,
                        journal_name=_safe_str(row.get("journal_name")) or None,
                        pub_url=_safe_str(row.get("pub_url")) or None,
                    )
                    for row in recent_rows
                ],
            )

    latest_dates = read_crm_all_latest_interaction_dates()
    has_history = str(hcp_mdm_id) in latest_dates
    if not has_history and persona == "msl":
        has_history = bool(
            get_hcp_card_interactions(
                provider_user_id,
                hcp_mdm_id,
                persona=persona,
                visible_personas=["msl"],
                territory_scope=territory_scope,
                limit=1,
                raise_on_error=True,
            )
        )

    site_info = HCPSiteInfo(
        site_mdm_id=_safe_int(row.get("site_mdm_id")),
        site_name=_safe_str(row.get("site_name")),
        site_address_1=_safe_str(row.get("site_address_1")),
        site_city=_safe_str(row.get("site_city")),
        site_state=_safe_str(row.get("site_state")),
        site_zip=_safe_str(row.get("site_zip")),
    )

    hcp_attributes = HCPAttributes(
        total_diagnosed_ln_patient_count=_safe_int(
            row.get("total_diagnosed_ln_patient_count")
        ),
        advanced_therapy_for_ln_patients_count=_safe_int(
            row.get("advanced_therapy_for_ln_patients_count")
        ),
        standard_therapy_for_ln_patients_count=_safe_int(
            row.get("standard_therapy_for_ln_patients_count")
        ),
        genentech_discount_program_eligible=_safe_str(
            row.get("genentech_discount_program_eligible_flag")
        ),
    )

    additional_details = HCPAdditionalDetails(
        hcp_npi_number=_safe_int(row.get("hcp_npi_number")),
        hcp_type=_safe_str(row.get("hcp_type")),
        hcp_sub_type=_safe_str(row.get("hcp_sub_type")),
        hcp_personas=_safe_str(row.get("hcp_personas")),
        hcp_gender=_safe_str(row.get("hcp_gender")),
        hcp_years_in_practice=_safe_int(row.get("hcp_years_in_practice")),
        hcp_address_1=_safe_str(row.get("hcp_address_1")),
        hcp_address_2=_safe_str(row.get("hcp_address_2")),
        hcp_city=_safe_str(row.get("hcp_city")),
        hcp_state=_safe_str(row.get("hcp_state")),
        hcp_zip=_safe_str(row.get("hcp_zip")),
        benlysta_sc=_safe_int(row.get("benlysta_sc")),
        benlysta_iv=_safe_int(row.get("benlysta_iv")),
        rtx_or_biosimilars=_safe_int(row.get("rtx_or_biosimilars")),
        saphnelo=_safe_int(row.get("saphnelo")),
        hcp_ecosystem_name=_safe_str(row.get("hcp_ecosystem_name")),
        hcp_ecosystem_code=_safe_str(row.get("hcp_ecosystem_code")),
        has_interaction_history=has_history,
    )

    def _collect(row_dict: Dict[str, Any], keys: tuple[str, ...]) -> List[str]:
        out: List[str] = []
        for key in keys:
            value = _safe_str(row_dict.get(key))
            if value:
                out.append(value)
        return out

    crm_link = _get_crm_link_data_for_hcp(hcp_mdm_id)

    return HCPDetailResponse(
        hcp_mdm_id=int(row["hcp_mdm_id"])
        if row.get("hcp_mdm_id") is not None
        else hcp_mdm_id,
        hcp_name=_safe_str(row.get("hcp_name")),
        hcp_first_name=_safe_str(row.get("hcp_first_name")),
        hcp_last_name=_safe_str(row.get("hcp_last_name")),
        primary_specialty=_safe_str(row.get("primary_phyn_spcl_desc")),
        secondary_specialty=_safe_str(row.get("secondary_phyn_spcl_desc")),
        site_info=site_info,
        hcp_attributes=hcp_attributes,
        primary_drivers=_collect(row, ("top_1_driver", "top_2_driver")),
        barriers=_collect(row, ("top_1_barrier", "top_2_barrier")),
        additional_details=additional_details,
        publication_summary=publication_summary,
        crm_link=crm_link,
    )


def _get_all_sites_from_db(
    provider_user_id: str,
    page: int,
    limit: int,
    search: Optional[str],
    sort_by: str,
    sort_order: str,
    persona: str,
    territory_scope: str = "region",
) -> Dict[str, Any]:
    from libs.structured_data.queries import list_sites_for_tam

    rows, total = list_sites_for_tam(
        provider_user_id,
        page=page,
        limit=limit,
        search=search,
        sort_by=sort_by,
        sort_order=sort_order,
        persona=persona,
        territory_scope=territory_scope,
        raise_on_error=True,
    )

    items: List[dict] = []
    for row in rows:
        raw_site_id = row.get("site_mdm_id")
        try:
            site_mdm_id_int = int(raw_site_id) if raw_site_id is not None else 0
        except (TypeError, ValueError):
            continue
        item = SiteListItem(
            site_mdm_id=site_mdm_id_int,
            site_name=_safe_str(row.get("site_name")),
            site_address_1=_safe_str(row.get("site_address_1")),
            site_city=_safe_str(row.get("site_city")),
            site_state=_safe_str(row.get("site_state")),
            site_zip=_safe_str(row.get("site_zip")),
            site_type=_safe_str(row.get("site_type")) or None,
            site_sub_type=_safe_str(row.get("site_sub_type")) or None,
            corp_name=_safe_str(row.get("corp_name")) or None,
            account_priority=_safe_str(row.get("account_priority")) or None,
            total_number_of_hcp=_safe_int(row.get("total_number_of_hcp")),
            number_of_unique_patients_diagnosed=_safe_int(
                row.get("number_of_unique_patients_diagnosed")
            ),
            genentech_discount_program_eligible_flag=_safe_str(
                row.get("genentech_discount_program_eligible_flag")
            )
            or None,
            publication_count=_safe_int(row.get("publication_count")),
        )
        items.append(item.model_dump())

    return {
        "data": items,
        "total": total,
        "page": page,
        "limit": limit,
        "pages": (total + limit - 1) // limit if total > 0 else 1,
    }


def _get_site_by_id_from_db(
    provider_user_id: str,
    site_mdm_id: int,
    persona: str,
    territory_scope: str = "region",
) -> Optional[SiteDetailResponse]:
    from libs.structured_data.queries import (
        get_site_detail,
        get_site_publication_summary,
        list_hcps_at_site,
    )

    row = get_site_detail(
        provider_user_id,
        site_mdm_id,
        persona=persona,
        territory_scope=territory_scope,
        raise_on_error=True,
    )
    if row is None:
        return None

    publication_summary: Optional[SitePublicationSummary] = None
    if persona == "msl":
        pub_row = get_site_publication_summary(
            provider_user_id,
            site_mdm_id,
            persona=persona,
            territory_scope=territory_scope,
            raise_on_error=True,
        )
        if pub_row is not None:
            publication_summary = SitePublicationSummary(
                total_publications=_safe_int(pub_row.get("total_publications")),
                lupus_nephritis_publications=_safe_int(
                    pub_row.get("lupus_nephritis_publications")
                ),
                clinical_trial_publications=_safe_int(
                    pub_row.get("clinical_trial_publications")
                ),
                hcps_with_publications=_safe_int(pub_row.get("hcps_with_publications")),
                latest_publication_date=_safe_str(
                    pub_row.get("latest_publication_date")
                ),
                latest_publication_title=_safe_str(
                    pub_row.get("latest_publication_title")
                ),
                latest_publication_journal=_safe_str(
                    pub_row.get("latest_publication_journal")
                ),
            )

    # Scope HCPs-at-site to this user's persona-scoped ecosystems so the list
    # matches the enclosing territory-scoped site
    # response.
    hcp_pairs = list_hcps_at_site(
        site_mdm_id,
        user_id=provider_user_id,
        persona=persona,
        raise_on_error=True,
    )
    hcps: Dict[str, int] = {}
    for pair in hcp_pairs:
        name = _safe_str(pair.get("hcp_name"))
        raw_id = pair.get("hcp_mdm_id")
        if not name or raw_id is None:
            continue
        try:
            hcps[name] = int(raw_id)
        except (TypeError, ValueError):
            continue

    corp_info = SiteCorpInfo(
        corp_mdm_id=_safe_int(row.get("corp_mdm_id")),
        corp_name=_safe_str(row.get("corp_name")),
        corp_address_1=_safe_str(row.get("corp_address_1")),
        corp_address_2=_safe_str(row.get("corp_address_2")),
        corp_city=_safe_str(row.get("corp_city")),
        corp_state=_safe_str(row.get("corp_state")),
        corp_zip=_safe_str(row.get("corp_zip")),
        corp_type=_safe_str(row.get("corp_type")) or None,
        corp_sub_type=_safe_str(row.get("corp_sub_type")) or None,
    )

    def _safe_float(value: Any) -> Optional[float]:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    site_metrics = SiteMetrics(
        account_priority=_safe_str(row.get("account_priority")) or None,
        number_of_unique_patients_diagnosed=_safe_int(
            row.get("number_of_unique_patients_diagnosed")
        ),
        number_of_unique_standard_therapy_patients=_safe_int(
            row.get("number_of_unique_standard_therapy_patients")
        ),
        number_of_unique_advanced_therapy_patients=_safe_int(
            row.get("number_of_unique_advanced_therapy_patients")
        ),
        number_of_all_rheums=_safe_int(row.get("number_of_all_rheums")),
        number_of_all_nephs=_safe_int(row.get("number_of_all_nephs")),
        # The DB path always queries `list_hcps_at_site`, so `hcps` reflects
        # the authoritative count for this site (0 is a valid answer). Matches
        # CSV `site_hcp_count is not None` semantics.
        total_number_of_hcp=len(hcps),
        benlysta_sc=_safe_int(row.get("benlysta_sc")),
        benlysta_iv=_safe_int(row.get("benlysta_iv")),
        rtx_or_biosimilars=_safe_int(row.get("rtx_or_biosimilars")),
        saphnelo=_safe_int(row.get("saphnelo")),
        genentech_discount_program_eligible_flag=_safe_str(
            row.get("genentech_discount_program_eligible_flag")
        )
        or None,
        actemra_target_flag=_safe_str(row.get("actemra_target_flag")) or None,
        actemra_iv_sc_sales_2h25=_safe_str(row.get("actemra_iv_sc_sales_2h25")) or None,
        actemra_iv_sales_2h25=_safe_str(row.get("actemra_iv_sales_2h25")) or None,
        actemra_sc_sales_2h25=_safe_str(row.get("actemra_sc_sales_2h25")) or None,
        actemra_iv_ms_q4_25=_safe_str(row.get("actemra_iv_ms_q4_25")) or None,
        actemra_sc_ms_q4_25=_safe_str(row.get("actemra_sc_ms_q4_25")) or None,
    )

    raw_site_id = row.get("site_mdm_id")
    try:
        site_mdm_id_int = int(raw_site_id) if raw_site_id is not None else site_mdm_id
    except (TypeError, ValueError):
        site_mdm_id_int = site_mdm_id

    return SiteDetailResponse(
        site_mdm_id=site_mdm_id_int,
        site_name=_safe_str(row.get("site_name")),
        site_address_1=_safe_str(row.get("site_address_1")),
        site_address_2=_safe_str(row.get("site_address_2")),
        site_city=_safe_str(row.get("site_city")),
        site_state=_safe_str(row.get("site_state")),
        site_zip=_safe_str(row.get("site_zip")),
        site_type=_safe_str(row.get("site_type")) or None,
        site_sub_type=_safe_str(row.get("site_sub_type")) or None,
        site_latitude=_safe_float(row.get("site_latitude")),
        site_longitude=_safe_float(row.get("site_longitude")),
        site_ecosystem_code=_safe_str(row.get("site_ecosystem_code")),
        site_ecosystem_name=_safe_str(row.get("site_ecosystem_name")),
        corp_info=corp_info,
        site_metrics=site_metrics,
        hcps=hcps,
        publication_summary=publication_summary,
    )
