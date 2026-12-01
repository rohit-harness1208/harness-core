"""
v2 HCP Directory service.

Delegates all data access to the tenant-specific HCPDirectoryProvider
(resolved via tenant contract registry). This module only handles:
- Response model construction (v2 Pydantic models)
- Tenant metric transformation (config → TenantMetric[])

Copied from ``hcp_directory/services/hcp_service_v2.py``. Changes: the tenant
is ``deployment.tenant_name`` (``TENANT_NAME``), read when used instead of at
import. The client's HCPDirectoryProvider comes from the client's pack
(``HcpDirectorySource``); ``filter_for_scope`` is field insights' copy of
``libs/tenant_contract/card_scope.py``.
"""

import re
from decimal import Decimal
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from libs.data_models.hcp.hcp_models import (
    HCPPublicationListItem,
    HCPPublicationSummary,
    HCPCrmFocusArea,
    HCPCrmLinkData,
    HCPCrmMedicalEvent,
    SitePublicationSummary,
)
from libs.data_models.hcp.hcp_models_v2 import (
    AddressV2,
    AlignmentHCOListItem,
    AlignmentHCPListItem,
    CardSection,
    ConnectedHCO,
    EcosystemV2,
    HCPDetailResponseV2,
    HCPListItemV2,
    HCPSiteInfoV2,
    ListFilter,
    ListTab,
    RelatedAccount,
    RelatedAccountLevel,
    SiteAddressV2,
    SiteCorpInfoV2,
    SiteDetailResponseV2,
    SiteListItemV2,
    TenantMetric,
)
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.features.field_insights.domain.card_scope import filter_for_scope
from control_plane.features.field_insights.extension_points import HcpDirectorySource
from control_plane.tenancy import client_extensions

logger = get_logger(__name__)


def _get_provider():
    # TENANT_NAME, read when used (was read into _TENANT_NAME at import).
    return client_extensions(get_settings().deployment.tenant_name).get(
        HcpDirectorySource
    )


# ---------------------------------------------------------------------------
# Value helpers
# ---------------------------------------------------------------------------


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _safe_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> Optional[float]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_metric_value(raw: Any) -> Optional[Union[int, float, str, bool]]:
    if raw is None:
        return None
    if isinstance(raw, float) and pd.isna(raw):
        return None
    if hasattr(raw, "item"):
        try:
            return raw.item()
        except Exception:
            pass
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    return raw


def _collect(row: Dict[str, Any], keys: tuple) -> List[str]:
    out: List[str] = []
    for key in keys:
        val = _safe_str(row.get(key))
        if val:
            out.append(val)
    return out


def _format_metric_value(raw: Any, value_format: Optional[str]) -> Any:
    """Apply a config-declared display format to a metric value.

    ``yes_no`` renders a boolean as "Yes"/"No" so the card stops showing the raw
    Python literals ``true``/``false``. Formatting happens here rather than in the
    frontend because ``TenantMetric.metric_value`` already accepts a string, so the
    card renders it as-is with no frontend change.

    **None stays None.** For the targeting flags a NULL is genuinely *unknown* —
    the HCP has an alignment row with the flag unset — and the card renders None as
    "—", which is the distinction the rep asked for. Note this is deliberately
    NARROWER than the territory map and the list filters, which fold NULL to false
    via ``bool_or(COALESCE(flag, FALSE))`` because a badge and a filter only have
    two states. A detail card can afford three.
    """
    if value_format == "yes_no":
        if raw is None:
            return None
        return "Yes" if bool(raw) else "No"
    if value_format == "percent":
        # A 0-1 ratio rendered as a whole percent. NULL stays NULL ("no source record",
        # rendered "—"), never "0%". A real but tiny share reads "<1%" rather than a
        # "0%" that would claim the HCP has none.
        # hcp_metrics.metric_value is NUMERIC, so a pivot MAX() arrives as Decimal.
        if isinstance(raw, Decimal):
            raw = float(raw)
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return raw
        pct = raw * 100
        if 0 < pct < 0.5:
            return "<1%"
        return f"{int(pct + 0.5)}%"
    if value_format == "writer_status":
        # JET writer-status ordinal: 0 = non-writer, 2 = writer, 3 = high-volume /
        # recent adopter. There is no 1. A bare "2" on a card tile means nothing to
        # a rep, so the label is resolved here.
        #
        # NULL RENDERS AS "Non-writer", which deliberately DIVERGES from the
        # yes_no rule above — and the reason is that the two NULLs mean different
        # things. For a targeting flag, NULL means the HCP has an alignment row
        # with the flag unset: genuinely unknown, so "—" is right. Here NULL means
        # the jet_feature_master feed wrote no row, and it writes no row precisely
        # BECAUSE the value was zero. Measured 2026-08-29: 2,708 HCPs carry a
        # Rybrevant row (2 or 3) out of ~57,600 populated at source, so rendering
        # "—" would show "unknown" to ~94% of reps about something we do know.
        #
        # The exposure this accepts: if the whole feed failed to load, every HCP
        # would read "Non-writer" rather than "—". That is a feed-level outage,
        # detectable from mnsclc_pool_52w being empty across the board, and not
        # something a single tile can caveat.
        return {0: "Non-writer", 2: "Writer", 3: "High-volume writer"}.get(
            int(raw) if raw is not None else 0, "Non-writer"
        )
    return raw


def _resolve_card_scope(provider: Any, provider_user_id: str) -> Optional[str]:
    """The viewer's card scope, or None when unknown.

    Never raises: a failed lookup degrades to the shared (unscoped) card rather than
    taking the whole detail response down, and it fails CLOSED, so a lookup failure
    can never show one sleeve another's tiles.
    """
    try:
        scope = provider.resolve_card_scope(provider_user_id)
    except Exception as e:
        logger.warning("Card scope unavailable for %s: %s", provider_user_id, e)
        return None
    return scope if isinstance(scope, str) and scope.strip() else None


def _zero_filled(row: Dict[str, Any], configs: List[dict]) -> Dict[str, Any]:
    """Raw values by column, with unstored zeros restored inside a ``zero_fill_group``.

    Some feeds omit zero-valued rows (the lung payer mix stores no 0% share), so for an
    HCP that HAS any value in the group the missing members are 0, not unknown. An HCP
    with none at all stays unknown. Measured on dev 2026-10-20: for all 18,614 lung HCPs
    with any payer value the three shares sum to 1 once the missing ones read as 0.
    """
    values = {mc["db_column"]: row.get(mc["db_column"]) for mc in configs}
    groups: Dict[str, List[str]] = {}
    for mc in configs:
        group = mc.get("zero_fill_group")
        if group:
            groups.setdefault(group, []).append(mc["db_column"])
    for columns in groups.values():
        if any(values[c] is not None for c in columns):
            for c in columns:
                if values[c] is None:
                    values[c] = 0
    return values


def _build_tenant_metrics(
    row: Dict[str, Any], configs: List[dict]
) -> List[TenantMetric]:
    values = _zero_filled(row, configs)
    return [
        TenantMetric(
            metric_name=mc["metric_name"],
            metric_key=mc["metric_key"],
            metric_value=_format_metric_value(
                _safe_metric_value(values[mc["db_column"]]), mc.get("value_format")
            ),
            metric_category=mc["metric_category"],
            order=mc.get("order"),
            metric_group=mc.get("group"),
            metric_group_label=mc.get("group_label"),
        )
        for mc in configs
    ]


def _build_narrative_metrics(
    provider: Any, entity_type: str, row: Dict[str, Any]
) -> List[TenantMetric]:
    """Provider-supplied metrics whose label is data-driven (see the contract's
    ``get_narrative_card_metrics``).

    Wrapped defensively end to end: this is an additive row on a card the rep
    relies on, so a tenant provider that raises, returns junk, or omits a
    required field costs that one row and never the whole card. Malformed
    entries are dropped individually rather than failing the batch.
    """
    try:
        raw = provider.get_narrative_card_metrics(entity_type, row)
        entries = list(raw or [])
    except Exception as e:
        logger.warning("Narrative card metrics unavailable for %s: %s", entity_type, e)
        return []

    metrics: List[TenantMetric] = []
    for entry in entries:
        try:
            metrics.append(TenantMetric(**entry))
        except Exception as e:
            logger.warning("Skipping malformed narrative metric %r: %s", entry, e)
    return metrics


def _level_sort_key(level: str) -> tuple:
    """Order hierarchy levels numerically: L2 < L3 < L4 < L5.

    Numeric rather than lexicographic so a future "L10" cannot sort before "L2".
    Anything that does not match ``L<digits>`` sorts last, by name, rather than
    raising — an unrecognised level should still reach the card.
    """
    m = re.match(r"^L(\d+)$", level or "")
    return (0, int(m.group(1)), "") if m else (1, 0, level or "")


def _build_related_accounts(
    grouped: Optional[Dict[str, List[dict]]],
) -> List[RelatedAccountLevel]:
    """Map the provider's level→accounts mapping to typed response models.

    The provider returns ``{"<level>": [...]}`` already ranked within each level by
    HCP count. A falsy or empty mapping yields an empty list so the response never
    breaks.

    ⚠️ Levels are read from the mapping, NOT from a hardcoded tuple. This iterated
    ``("L3", "L4", "L5")`` until 2026-09-24, which silently DROPPED any other level.
    That mattered the moment the provider began emitting the viewed account itself
    at its own derived level (ticket 199): that node is L2 for 90.9% of affiliated
    accounts, so the whole feature would have been a no-op — the section would have
    stayed exactly as empty as before, with nothing in the response to show it had
    been added. Caught by Bugbot, not by the tests, because both the provider tests
    and the service tests only ever used L3/L4/L5 fixtures.
    """
    if not grouped:
        return []

    levels: List[RelatedAccountLevel] = []
    for level in sorted(grouped, key=_level_sort_key):
        accounts = grouped.get(level)
        if not accounts:
            continue
        levels.append(
            RelatedAccountLevel(
                level=level,
                accounts=[
                    RelatedAccount(
                        source_site_id=_safe_str(a.get("source_site_id")) or None,
                        site_name=_safe_str(a.get("site_name")) or None,
                        site_type=_safe_str(a.get("site_type")) or None,
                        city=_safe_str(a.get("city")) or None,
                        state=_safe_str(a.get("state")) or None,
                        hcp_count=_safe_int(a.get("hcp_count")),
                        is_self=bool(a.get("is_self")),
                    )
                    for a in accounts
                ],
            )
        )
    return levels


def _sort_by_order(items: List[Any], get_order) -> List[Any]:
    """Stable sort by an optional integer ``order``.

    Entries whose order is ``None`` keep their existing relative position by
    falling back to their array index. Python's ``sorted`` is stable, so equal
    keys preserve input order — gap-of-10 ordering and missing-order fallback
    both work without renumbering.
    """
    indexed = list(enumerate(items))
    indexed.sort(
        key=lambda pair: (get_order(pair[1]) is None, get_order(pair[1]), pair[0])
    )
    return [item for _, item in indexed]


def _build_sections(
    section_configs: List[dict],
    fields_source: Dict[str, Any],
    tenant_metrics: List[TenantMetric],
) -> List[CardSection]:
    """Assemble ordered card sections from tenant config.

    A section either pulls a static ``fields`` payload from ``fields_source`` or
    pulls the tenant metrics whose ``metric_category`` is listed in
    ``metric_categories`` (``["*"]`` selects all). Sections are sorted by their
    ``order`` (gap-of-10 convention); metrics within a metric section are sorted
    by their own ``order``. Both sorts are stable, so entries missing ``order``
    keep their config/array position. Returns ``[]`` when no config is present,
    preserving backward compatibility.
    """
    sections: List[CardSection] = []
    for sc in section_configs:
        metrics: Optional[List[TenantMetric]] = None
        fields: Optional[Dict[str, Any]] = None

        categories = sc.get("metric_categories")
        field_keys = sc.get("fields")

        if categories is not None:
            if "*" in categories:
                selected = list(tenant_metrics)
            else:
                allowed = set(categories)
                selected = [m for m in tenant_metrics if m.metric_category in allowed]
            metrics = _sort_by_order(selected, lambda m: m.order)
        elif field_keys is not None:
            fields = {key: fields_source.get(key) for key in field_keys}

        sections.append(
            CardSection(
                type=sc["type"],
                order=sc["order"],
                title=sc.get("title"),
                fields=fields,
                metrics=metrics,
            )
        )

    return _sort_by_order(sections, lambda s: s.order)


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


def _build_alignment_hco_item(row: Dict[str, Any]) -> Optional[dict]:
    """Map a provider HCO alignment row to an ``AlignmentHCOListItem`` dict.

    Shared by ``search_alignments`` (entity_type=HCO) and
    ``search_hco_hierarchy``, which return the same row shape.
    """
    raw_id = row.get("site_mdm_id")
    try:
        site_id = int(raw_id) if raw_id is not None else 0
    except (TypeError, ValueError):
        return None
    item = AlignmentHCOListItem(
        site_provider_id=site_id,
        site_name=_safe_str(row.get("site_name")),
        site_address=AddressV2(
            address_1=_safe_str(row.get("site_address_1")),
            city=_safe_str(row.get("site_city")),
            state=_safe_str(row.get("site_state")),
            zip=_safe_str(row.get("site_zip")),
        ),
        site_type=_safe_str(row.get("site_type")) or None,
        site_sub_type=_safe_str(row.get("site_sub_type")) or None,
        corp_name=_safe_str(row.get("corp_name")) or None,
        account_priority=_safe_str(row.get("account_priority")) or None,
        total_number_of_hcp=_safe_int(row.get("total_number_of_hcp")),
    )
    return item.model_dump()


def _has_crm_link_data(crm_link: HCPCrmLinkData) -> bool:
    return bool(crm_link.focus_areas or crm_link.medical_events)


def _append_default_crm_section(
    sections: List[CardSection],
    crm_link: HCPCrmLinkData,
) -> List[CardSection]:
    if not _has_crm_link_data(crm_link):
        return sections

    has_configured_crm_section = any(
        section.type == "crm_link"
        or (section.fields is not None and "crm_link" in section.fields)
        for section in sections
    )
    if has_configured_crm_section:
        return sections

    next_order = max((section.order for section in sections), default=0) + 10
    return _sort_by_order(
        sections
        + [
            CardSection(
                type="crm_link",
                order=next_order,
                title="Crm Link",
                fields={"crm_link": crm_link.model_dump(mode="json")},
            )
        ],
        lambda s: s.order,
    )


def _get_crm_link_data_for_hcp(
    provider,
    provider_user_id: str,
    hcp_mdm_id: int,
    persona: str,
    territory_scope: str,
) -> HCPCrmLinkData:
    try:
        return _build_crm_link_data(
            provider.get_hcp_crm_focus_areas(
                provider_user_id,
                hcp_mdm_id,
                persona,
                territory_scope,
            ),
            provider.get_hcp_crm_medical_events(
                provider_user_id,
                hcp_mdm_id,
                persona,
                territory_scope,
            ),
        )
    except Exception as exc:
        logger.warning("Failed to load Crm Link HCP directory data: %s", exc)
        return HCPCrmLinkData()


# ---------------------------------------------------------------------------
# Service class
# ---------------------------------------------------------------------------


class HCPServiceV2:
    @staticmethod
    def get_list_tabs() -> Optional[List[dict]]:
        """Config-driven flashcard list-view tabs, sorted ascending by ``order``.

        Reads ``hcp_directory.list_tabs`` from the resolved tenant config via the
        provider (not hardcoded per tenant). Returns None when the tenant has no
        ``list_tabs`` configured, so the ``tabs`` field is omitted for existing
        clients. Additive only — does not affect ``view_scope`` filtering.
        """
        raw = _get_provider().get_list_tabs()
        if not raw:
            return None
        tabs = [
            ListTab(
                scope=_safe_str(t.get("scope")),
                label=_safe_str(t.get("label")),
                order=_safe_int(t.get("order")),
            )
            for t in raw
        ]
        tabs = _sort_by_order(tabs, lambda t: t.order)
        return [t.model_dump() for t in tabs]

    @staticmethod
    def get_list_filters() -> Optional[List[dict]]:
        """Config-driven flashcard list-view filters, sorted ascending by ``order``.

        Exact sibling of :meth:`get_list_tabs`: reads ``hcp_directory.list_filters``
        via the provider, returns None when the tenant configures none so the
        ``filters`` field is omitted for existing clients. Metadata only — the query
        parameters do the filtering.
        """
        raw = _get_provider().get_list_filters()
        if not raw:
            return None
        filters = [
            ListFilter(
                key=_safe_str(f.get("key")),
                label=_safe_str(f.get("label")),
                type=_safe_str(f.get("type")),
                scopes=[_safe_str(s) for s in (f.get("scopes") or [])],
                order=_safe_int(f.get("order")),
                options_endpoint=_safe_str(f.get("options_endpoint")) or None,
            )
            for f in raw
        ]
        filters = _sort_by_order(filters, lambda f: f.order)
        return [f.model_dump() for f in filters]

    @staticmethod
    def get_specialties(
        provider_user_id: Optional[str], view_scope: str = "region"
    ) -> List[str]:
        if not provider_user_id:
            return []
        p = _get_provider()
        persona = p.resolve_persona(provider_user_id)
        return p.get_specialties(provider_user_id, persona, view_scope)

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
        dep_target: Optional[bool] = None,
        call_plan_target: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if not provider_user_id:
            return {"data": [], "total": 0, "page": page, "limit": limit, "pages": 1}

        p = _get_provider()
        persona = p.resolve_persona(provider_user_id)
        # Targeting kwargs are passed ONLY when actually requested. The contract's
        # get_all_hcps signature does not carry them, and a provider for a tenant
        # that declares no targeting filters does not accept them, so passing them
        # unconditionally would TypeError on every such directory request.
        # Omitted-when-None keeps that call byte-identical to before for those
        # tenants and for the majority of clienta requests; the route rejects a filter
        # the tenant does not declare, so a non-supporting provider is never handed
        # one. Guarded by tests/unit/hcp_directory/test_v2_targeting_filters.py.
        targeting = {
            k: v
            for k, v in (
                ("dep_target", dep_target),
                ("call_plan_target", call_plan_target),
            )
            if v is not None
        }
        result = p.get_all_hcps(
            provider_user_id,
            page,
            limit,
            search,
            specialty,
            sort_by,
            sort_order,
            persona,
            view_scope,
            **targeting,
        )

        items: List[dict] = []
        for row in result["data"]:
            item = HCPListItemV2(
                hcp_provider_id=int(row["hcp_mdm_id"]),
                hcp_name=_safe_str(row.get("hcp_name")),
                hcp_first_name=_safe_str(row.get("hcp_first_name")) or None,
                hcp_last_name=_safe_str(row.get("hcp_last_name")) or None,
                primary_specialty=_safe_str(row.get("primary_phyn_spcl_desc")) or None,
                site_name=_safe_str(row.get("site_name")) or None,
                last_interaction_date=row.get("last_interaction_date"),
                publication_count=_safe_int(row.get("publication_count")),
                # Absent keys stay None: outside the alignment scopes there is no
                # alignment row, so the flags are undefined rather than false.
                dep_target=row.get("dep_target"),
                call_plan_target=row.get("call_plan_target"),
            )
            items.append(item.model_dump())

        return {
            "data": items,
            "total": result["total"],
            "page": result["page"],
            "limit": result["limit"],
            "pages": result["pages"],
        }

    @staticmethod
    def search_alignments(
        provider_user_id: Optional[str],
        entity_type: str,
        page: int = 1,
        limit: int = 20,
        search: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Keyword-search the field user's current alignment for HCP or HCO rows.

        Always alignment-scoped (no ``view_scope`` toggle) — distinct from
        ``get_all_hcps``/``get_all_sites``, which list the whole directory.
        """
        if not provider_user_id:
            return {"data": [], "total": 0, "page": page, "limit": limit, "pages": 1}

        p = _get_provider()
        result = p.search_alignments(provider_user_id, entity_type, page, limit, search)

        items: List[dict] = []
        if entity_type == "HCO":
            for row in result["data"]:
                item = _build_alignment_hco_item(row)
                if item is not None:
                    items.append(item)
        else:
            for row in result["data"]:
                raw_site_id = row.get("site_mdm_id")
                connected_hco = None
                if raw_site_id is not None:
                    connected_hco = ConnectedHCO(
                        site_provider_id=_safe_int(raw_site_id),
                        site_name=_safe_str(row.get("site_name")) or None,
                        site_address=AddressV2(
                            address_1=_safe_str(row.get("site_address_1")),
                            address_2=_safe_str(row.get("site_address_2")),
                            city=_safe_str(row.get("site_city")),
                            state=_safe_str(row.get("site_state")),
                            zip=_safe_str(row.get("site_zip")),
                        ),
                        site_type=_safe_str(row.get("site_type")) or None,
                    )
                item = AlignmentHCPListItem(
                    hcp_provider_id=int(row["hcp_mdm_id"]),
                    hcp_name=_safe_str(row.get("hcp_name")),
                    hcp_first_name=_safe_str(row.get("hcp_first_name")) or None,
                    hcp_last_name=_safe_str(row.get("hcp_last_name")) or None,
                    primary_specialty=_safe_str(row.get("primary_phyn_spcl_desc"))
                    or None,
                    connected_hco=connected_hco,
                )
                items.append(item.model_dump())

        return {
            "data": items,
            "total": result["total"],
            "page": result["page"],
            "limit": result["limit"],
            "pages": result["pages"],
        }

    @staticmethod
    def search_hco_hierarchy(
        provider_user_id: Optional[str],
        page: int = 1,
        limit: int = 20,
        search: str = "",
    ) -> Dict[str, Any]:
        """Keyword-search the field user's aligned HCOs by their L2-L5 corporate
        lineage — matches the account's own name/city OR any of its
        intermediate owners / top corporate parent, not just the account
        itself. HCO-only; always alignment-scoped.
        """
        if not provider_user_id:
            return {"data": [], "total": 0, "page": page, "limit": limit, "pages": 1}

        p = _get_provider()
        result = p.search_hco_hierarchy(provider_user_id, page, limit, search)

        items: List[dict] = []
        for row in result["data"]:
            item = _build_alignment_hco_item(row)
            if item is not None:
                items.append(item)

        return {
            "data": items,
            "total": result["total"],
            "page": result["page"],
            "limit": result["limit"],
            "pages": result["pages"],
        }

    @staticmethod
    def get_hcp_by_id(
        provider_user_id: Optional[str],
        hcp_mdm_id: int,
        view_scope: str = "region",
    ) -> Optional[HCPDetailResponseV2]:
        if not provider_user_id:
            return None

        p = _get_provider()
        persona = p.resolve_persona(provider_user_id)

        row = p.get_hcp_detail(provider_user_id, hcp_mdm_id, persona, view_scope)
        if row is None:
            return None

        # Publication summary
        pub_data = p.get_hcp_publication_summary(
            provider_user_id, hcp_mdm_id, persona, view_scope
        )
        publication_summary = None
        if pub_data is not None:
            recent = pub_data.get("recent_publications", [])
            publication_summary = HCPPublicationSummary(
                total_publications=_safe_int(pub_data.get("total_publications")),
                lupus_nephritis_publications=_safe_int(
                    pub_data.get("lupus_nephritis_publications")
                ),
                clinical_trial_publications=_safe_int(
                    pub_data.get("clinical_trial_publications")
                ),
                latest_publication_date=_safe_str(
                    pub_data.get("latest_publication_date")
                ),
                latest_publication_title=_safe_str(
                    pub_data.get("latest_publication_title")
                ),
                latest_publication_journal=_safe_str(
                    pub_data.get("latest_publication_journal")
                ),
                recent_publications=[
                    HCPPublicationListItem(
                        publication_title=_safe_str(r.get("publication_title")),
                        publication_date=_safe_str(r.get("publication_date")) or None,
                        journal_name=_safe_str(r.get("journal_name")) or None,
                        pub_url=_safe_str(r.get("pub_url")) or None,
                    )
                    for r in recent
                ],
            )

        # Interaction history
        latest_dates = p.get_latest_interaction_dates()
        has_history = p.has_interaction_history(
            provider_user_id,
            hcp_mdm_id,
            persona,
            view_scope,
            latest_dates,
        )

        # Tenant metrics: config-based (static labels) + narrative (data-driven
        # labels, e.g. a JET super summary's own heading).
        # Filter by the scope the provider FETCHED with, not a second lookup: if its
        # lookup failed (so the pivot fetched nothing) a second one that happens to
        # succeed would list tiles whose values were never fetched. A provider that
        # does not report one falls back to resolving it here.
        card_scope = (
            row.get("card_scope")
            if "card_scope" in row
            else _resolve_card_scope(p, provider_user_id)
        )
        tenant_metrics = _build_tenant_metrics(
            row, filter_for_scope(p.get_metric_config("hcp_detail"), card_scope)
        )
        tenant_metrics.extend(_build_narrative_metrics(p, "hcp_detail", row))
        crm_link = _get_crm_link_data_for_hcp(
            p,
            provider_user_id,
            hcp_mdm_id,
            persona,
            view_scope,
        )

        response = HCPDetailResponseV2(
            hcp_provider_id=int(row["hcp_mdm_id"])
            if row.get("hcp_mdm_id") is not None
            else hcp_mdm_id,
            hcp_name=_safe_str(row.get("hcp_name")),
            hcp_first_name=_safe_str(row.get("hcp_first_name")),
            hcp_last_name=_safe_str(row.get("hcp_last_name")),
            primary_specialty=_safe_str(row.get("primary_phyn_spcl_desc")),
            secondary_specialty=_safe_str(row.get("secondary_phyn_spcl_desc")),
            hcp_npi_number=_safe_int(row.get("hcp_npi_number")),
            hcp_type=_safe_str(row.get("hcp_type")),
            hcp_sub_type=_safe_str(row.get("hcp_sub_type")),
            hcp_gender=_safe_str(row.get("hcp_gender")),
            hcp_years_in_practice=_safe_int(row.get("hcp_years_in_practice")),
            hcp_personas=_safe_str(row.get("hcp_personas")),
            hcp_address=AddressV2(
                address_1=_safe_str(row.get("hcp_address_1")),
                address_2=_safe_str(row.get("hcp_address_2")),
                city=_safe_str(row.get("hcp_city")),
                state=_safe_str(row.get("hcp_state")),
                zip=_safe_str(row.get("hcp_zip")),
            ),
            ecosystem=EcosystemV2(
                code=_safe_str(row.get("hcp_ecosystem_code")),
                name=_safe_str(row.get("hcp_ecosystem_name")),
            ),
            site_info=HCPSiteInfoV2(
                site_provider_id=_safe_int(row.get("site_mdm_id")),
                site_name=_safe_str(row.get("site_name")),
                site_address=AddressV2(
                    address_1=_safe_str(row.get("site_address_1")),
                    city=_safe_str(row.get("site_city")),
                    state=_safe_str(row.get("site_state")),
                    zip=_safe_str(row.get("site_zip")),
                ),
            ),
            primary_drivers=_collect(row, ("top_1_driver", "top_2_driver")),
            barriers=_collect(row, ("top_1_barrier", "top_2_barrier")),
            has_interaction_history=has_history,
            publication_summary=publication_summary,
            crm_link=crm_link,
            tenant_metrics=tenant_metrics,
        )

        # Additive ordered sections (config-driven; flat fields above are untouched).
        response.sections = _build_sections(
            filter_for_scope(p.get_section_config("hcp_detail"), card_scope),
            response.model_dump(mode="json"),
            tenant_metrics,
        )
        response.sections = _append_default_crm_section(
            response.sections,
            response.crm_link,
        )
        return response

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
            return {"data": [], "total": 0, "page": page, "limit": limit, "pages": 1}

        p = _get_provider()
        persona = p.resolve_persona(provider_user_id)
        result = p.get_all_sites(
            provider_user_id,
            page,
            limit,
            search,
            sort_by,
            sort_order,
            persona,
            view_scope,
        )
        site_list_metrics = p.get_metric_config("site_list")

        items: List[dict] = []
        for row in result["data"]:
            raw_id = row.get("site_mdm_id")
            try:
                site_id = int(raw_id) if raw_id is not None else 0
            except (TypeError, ValueError):
                continue
            item = SiteListItemV2(
                site_provider_id=site_id,
                site_name=_safe_str(row.get("site_name")),
                site_address=AddressV2(
                    address_1=_safe_str(row.get("site_address_1")),
                    city=_safe_str(row.get("site_city")),
                    state=_safe_str(row.get("site_state")),
                    zip=_safe_str(row.get("site_zip")),
                ),
                site_type=_safe_str(row.get("site_type")) or None,
                site_sub_type=_safe_str(row.get("site_sub_type")) or None,
                corp_name=_safe_str(row.get("corp_name")) or None,
                account_priority=_safe_str(row.get("account_priority")) or None,
                total_number_of_hcp=_safe_int(row.get("total_number_of_hcp")),
                publication_count=_safe_int(row.get("publication_count")),
                tenant_metrics=_build_tenant_metrics(row, site_list_metrics),
            )
            items.append(item.model_dump())

        return {
            "data": items,
            "total": result["total"],
            "page": result["page"],
            "limit": result["limit"],
            "pages": result["pages"],
        }

    @staticmethod
    def get_site_by_id(
        provider_user_id: Optional[str],
        site_mdm_id: int,
        view_scope: str = "region",
    ) -> Optional[SiteDetailResponseV2]:
        if not provider_user_id:
            return None

        p = _get_provider()
        persona = p.resolve_persona(provider_user_id)

        row = p.get_site_detail(provider_user_id, site_mdm_id, persona, view_scope)
        if row is None:
            return None

        # Publication summary
        pub_data = p.get_site_publication_summary(
            provider_user_id, site_mdm_id, persona, view_scope
        )
        publication_summary = None
        if pub_data is not None:
            publication_summary = SitePublicationSummary(
                total_publications=_safe_int(pub_data.get("total_publications")),
                lupus_nephritis_publications=_safe_int(
                    pub_data.get("lupus_nephritis_publications")
                ),
                clinical_trial_publications=_safe_int(
                    pub_data.get("clinical_trial_publications")
                ),
                hcps_with_publications=_safe_int(
                    pub_data.get("hcps_with_publications")
                ),
                latest_publication_date=_safe_str(
                    pub_data.get("latest_publication_date")
                ),
                latest_publication_title=_safe_str(
                    pub_data.get("latest_publication_title")
                ),
                latest_publication_journal=_safe_str(
                    pub_data.get("latest_publication_journal")
                ),
            )

        # HCPs at site
        hcp_pairs = p.list_hcps_at_site(site_mdm_id, provider_user_id, persona)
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

        # Tenant metrics: config-based (static) + dynamic (per-product Rx, etc.)
        tenant_metrics = _build_tenant_metrics(row, p.get_metric_config("site_detail"))
        dynamic_metrics = p.get_site_dynamic_metrics(site_mdm_id, None)
        for dm in dynamic_metrics:
            tenant_metrics.append(TenantMetric(**dm))
        tenant_metrics.extend(_build_narrative_metrics(p, "site_detail", row))

        # Related accounts: the account's OWN corporate lineage (L3/L4/L5 ancestors)
        # derived from its source_corp_id / parent_site_id links, grouped by level.
        # Additive; empty list when nothing comes back (e.g. non-J&J tenants whose
        # provider returns the default empty mapping).
        related_accounts = _build_related_accounts(
            p.get_site_related_accounts(site_mdm_id, None)
        )

        raw_site_id = row.get("site_mdm_id")
        try:
            site_id = int(raw_site_id) if raw_site_id is not None else site_mdm_id
        except (TypeError, ValueError):
            site_id = site_mdm_id

        response = SiteDetailResponseV2(
            site_provider_id=site_id,
            site_name=_safe_str(row.get("site_name")),
            site_type=_safe_str(row.get("site_type")) or None,
            site_sub_type=_safe_str(row.get("site_sub_type")) or None,
            site_address=SiteAddressV2(
                address_1=_safe_str(row.get("site_address_1")),
                address_2=_safe_str(row.get("site_address_2")),
                city=_safe_str(row.get("site_city")),
                state=_safe_str(row.get("site_state")),
                zip=_safe_str(row.get("site_zip")),
                latitude=_safe_float(row.get("site_latitude")),
                longitude=_safe_float(row.get("site_longitude")),
            ),
            ecosystem=EcosystemV2(
                code=_safe_str(row.get("site_ecosystem_code")),
                name=_safe_str(row.get("site_ecosystem_name")),
            ),
            corp_info=SiteCorpInfoV2(
                corp_provider_id=_safe_int(row.get("corp_mdm_id")),
                corp_name=_safe_str(row.get("corp_name")),
                corp_address=AddressV2(
                    address_1=_safe_str(row.get("corp_address_1")),
                    address_2=_safe_str(row.get("corp_address_2")),
                    city=_safe_str(row.get("corp_city")),
                    state=_safe_str(row.get("corp_state")),
                    zip=_safe_str(row.get("corp_zip")),
                ),
                corp_type=_safe_str(row.get("corp_type")) or None,
                corp_sub_type=_safe_str(row.get("corp_sub_type")) or None,
            ),
            account_priority=_safe_str(row.get("account_priority")) or None,
            total_number_of_hcp=len(hcps),
            hcps=hcps,
            publication_summary=publication_summary,
            tenant_metrics=tenant_metrics,
            related_accounts=related_accounts,
        )

        # Additive ordered sections (config-driven; flat fields above are untouched).
        response.sections = _build_sections(
            p.get_section_config("site_detail"),
            response.model_dump(mode="json"),
            tenant_metrics,
        )
        return response
