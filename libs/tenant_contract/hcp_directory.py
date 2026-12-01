"""Abstract interface for tenant-specific HCP directory data access."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class HCPDirectoryProvider(ABC):
    """Each tenant implements this to provide HCP/site data from its own data layer."""

    @abstractmethod
    def resolve_persona(self, provider_user_id: str) -> str:
        """Resolve the field user's active persona (e.g. 'tam', 'msl')."""
        ...

    def resolve_card_scope(self, provider_user_id: str) -> Optional[str]:
        """The audience key (e.g. a sleeve) that scopes the HCP flashcard config.

        Config entries carrying ``sub_tas`` are shown only to a viewer whose scope is
        listed; entries without it are shared (see ``libs.tenant_contract.card_scope``).
        Default ``None`` — "unknown" — which is harmless for a tenant whose config never
        uses ``sub_tas``. Blocking and must not raise; return ``None`` when unsure.
        """
        return None

    @abstractmethod
    def get_hcp_detail(
        self,
        user_id: str,
        hcp_mdm_id: int,
        persona: str,
        territory_scope: str,
    ) -> Optional[dict]:
        """Return a single HCP row dict (generic + metric columns), or None."""
        ...

    @abstractmethod
    def get_site_detail(
        self,
        user_id: str,
        site_mdm_id: int,
        persona: str,
        territory_scope: str,
    ) -> Optional[dict]:
        """Return a single site row dict (generic + metric columns), or None."""
        ...

    @abstractmethod
    def get_all_hcps(
        self,
        user_id: str,
        page: int,
        limit: int,
        search: Optional[str],
        specialty: Optional[str],
        sort_by: str,
        sort_order: str,
        persona: str,
        territory_scope: str,
    ) -> Dict[str, Any]:
        """Return paginated HCP list: {data: List[dict], total, page, limit, pages}."""
        ...

    @abstractmethod
    def get_all_sites(
        self,
        user_id: str,
        page: int,
        limit: int,
        search: Optional[str],
        sort_by: str,
        sort_order: str,
        persona: str,
        territory_scope: str,
    ) -> Dict[str, Any]:
        """Return paginated site list: {data: List[dict], total, page, limit, pages}."""
        ...

    @abstractmethod
    def get_specialties(
        self,
        user_id: str,
        persona: str,
        territory_scope: str,
    ) -> List[str]:
        """Return sorted list of unique HCP specialties."""
        ...

    @abstractmethod
    def get_hcp_publication_summary(
        self,
        user_id: str,
        hcp_mdm_id: int,
        persona: str,
        territory_scope: str,
    ) -> Optional[dict]:
        """Return publication summary dict for an HCP, or None."""
        ...

    @abstractmethod
    def get_site_publication_summary(
        self,
        user_id: str,
        site_mdm_id: int,
        persona: str,
        territory_scope: str,
    ) -> Optional[dict]:
        """Return publication summary dict for a site, or None."""
        ...

    @abstractmethod
    def get_latest_interaction_dates(self) -> Dict[str, Any]:
        """Return {hcp_mdm_id: last_interaction_date} for all HCPs."""
        ...

    @abstractmethod
    def has_interaction_history(
        self,
        user_id: str,
        hcp_mdm_id: int,
        persona: str,
        territory_scope: str,
        latest_dates: Dict[str, Any],
    ) -> bool:
        """Check if an HCP has any CRM interaction history."""
        ...

    @abstractmethod
    def list_hcps_at_site(
        self,
        site_mdm_id: int,
        user_id: str,
        persona: str,
    ) -> List[dict]:
        """Return [{hcp_mdm_id, hcp_name}, ...] for HCPs at a site."""
        ...

    @abstractmethod
    def get_metric_config(self, entity_type: str) -> List[dict]:
        """Return metric definitions for entity_type ('hcp_detail', 'site_detail', 'site_list')."""
        ...

    def get_section_config(self, entity_type: str) -> List[dict]:
        """Return ordered card-section definitions for entity_type ('hcp_detail', 'site_detail').

        Each section dict carries: ``type`` (str), ``order`` (int), optional ``title``,
        and a payload selector — either a static ``fields`` list or ``metric_categories``
        (the tenant-metric categories that belong to the section). Default: empty, meaning
        the response omits ``sections`` and only the flat fields are returned (back-compat).
        """
        return []

    def search_alignments(
        self,
        user_id: str,
        entity_type: str,
        page: int,
        limit: int,
        search: Optional[str],
    ) -> Dict[str, Any]:
        """Keyword-search the field user's current alignment for ``entity_type``
        ('HCP' or 'HCO'). Return paginated results:
        {data: List[dict], total, page, limit, pages}.

        Unlike ``get_all_hcps``/``get_all_sites`` (whole-directory list with a
        ``view_scope`` toggle), this is always alignment-scoped — there is no
        "all"/"ecosystem" fallback. Default: empty (tenants without
        alignment-scoped search return nothing).
        """
        return {"data": [], "total": 0, "page": page, "limit": limit, "pages": 1}

    def search_hco_hierarchy(
        self,
        user_id: str,
        page: int,
        limit: int,
        search: str,
    ) -> Dict[str, Any]:
        """Keyword-search the field user's aligned HCOs by their full L2-L5
        corporate lineage (the account itself plus its intermediate owners and
        top corporate parent), not just the account's own name. Return
        paginated HCO results: {data: List[dict], total, page, limit, pages}.

        Default: empty (tenants without a corporate hierarchy return nothing).
        """
        return {"data": [], "total": 0, "page": page, "limit": limit, "pages": 1}

    def get_list_tabs(self) -> List[dict]:
        """Return ordered flashcard list-view tab definitions for this tenant.

        Each tab dict carries: ``scope`` (a ``view_scope`` value), ``label`` (the
        display text), and optional ``order`` (gap-of-10 convention). Default: empty,
        meaning the list response omits ``tabs`` and the frontend keeps its own tab set
        (back-compat). This only supplies tab metadata; it does not affect filtering.
        """
        return []

    def get_list_filters(self) -> List[dict]:
        """Return ordered flashcard list-view FILTER definitions for this tenant.

        Sibling of :meth:`get_list_tabs`, same provisioning contract. Each dict
        carries ``key`` (the query parameter), ``label``, ``type``
        (``boolean`` | ``select`` | ``number``), ``scopes`` (the ``view_scope``
        values in which the filter is defined), optional ``order``, and optional
        ``options_endpoint`` for data-driven ``select`` values.

        Default: empty, meaning the list response omits ``filters`` and the frontend
        renders whatever filter set it already has (back-compat). Metadata only —
        it does not itself filter anything; the query parameters do.
        """
        return []

    def get_hcp_crm_focus_areas(
        self,
        user_id: str,
        hcp_mdm_id: int,
        persona: str,
        territory_scope: str,
    ) -> List[dict]:
        """Return Crm Link focus-area rows for an HCP. Default: no tenant data."""
        return []

    def get_hcp_crm_medical_events(
        self,
        user_id: str,
        hcp_mdm_id: int,
        persona: str,
        territory_scope: str,
    ) -> List[dict]:
        """Return Crm Link medical-event rows for an HCP. Default: no tenant data."""
        return []

    def get_site_dynamic_metrics(
        self,
        site_mdm_id: int,
        tenant_uuid: Any,
    ) -> List[dict]:
        """Return dynamically computed site metrics (e.g. per-product Rx volumes).

        Returns list of {metric_name, metric_key, metric_value, metric_category} dicts
        ready to be appended to tenant_metrics. Default: empty (use config-based metrics only).
        """
        return []

    def get_narrative_card_metrics(
        self,
        entity_type: str,
        detail: Dict[str, Any],
    ) -> List[dict]:
        """Return card metrics whose LABEL is data-driven, from an already-fetched
        detail row.

        Every entry in ``get_metric_config`` carries a STATIC ``metric_name``, so a
        row whose label comes from the data — e.g. a CRM narrative's own heading,
        which varies per record — cannot be expressed in config. This hook covers
        that case without a second query: the caller passes the detail dict it
        already has, and the provider derives zero or more rows from it.

        ``entity_type`` is ``"hcp_detail"`` or ``"site_detail"``. Returns a list of
        ``{metric_name, metric_key, metric_value, metric_category}`` dicts ready to
        append to ``tenant_metrics``; an EMPTY list is a normal, expected outcome
        and means the card shows no such row at all. Default: none.
        """
        return []

    def get_site_related_accounts(
        self,
        site_mdm_id: int,
        tenant_uuid: Any,
    ) -> Dict[str, List[dict]]:
        """Return the L3/L4/L5 parent accounts a site's HCPs roll up to.

        The result is grouped by affiliation level and ranked within each level by
        how many of the site's HCPs affiliate to that parent (the account itself is
        excluded from its own list). Shape::

            {"L3": [{source_site_id, site_name, site_type, city, state, hcp_count}, ...],
             "L4": [...], "L5": [...]}

        Default: empty (tenants without an affiliation hierarchy return nothing).
        """
        return {}

    def merge_structured_interaction_dates(
        self,
        latest_dates: Dict[str, Any],
        *,
        user_id: str,
        persona: str,
        rows: List[dict],
        territory_scope: str,
    ) -> None:
        """Merge structured-data interaction dates into CRM dates (MSL-only, optional)."""
        pass

    def attach_last_interaction_dates(
        self,
        rows: List[dict],
        latest_dates: Dict[str, Any],
    ) -> None:
        """Enrich rows in-place with last_interaction_date from latest_dates."""
        for row in rows:
            key = str(row.get("hcp_mdm_id", "")).strip()
            if key and key.endswith(".0") and key[:-2].isdigit():
                key = key[:-2]
            row["last_interaction_date"] = latest_dates.get(key) if key else None
