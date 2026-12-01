"""What a client pack plugs into field insights (exported through sdk).

Copied from ``libs/tenant_contract/`` (class names changed, methods unchanged):

- ``HcpDirectorySource`` (``hcp_directory.py``): the client's HCP directory.
- ``SmartRoutingSource`` (``smart_routing.py``): the client's aligned territory
  for the Territory Map, in the pre-Google ``TerritoryEntity`` shape (straight-
  line distance only); the shared service adds driving time, the composite
  score and clustering. Its models are field insights' copy of
  ``smart_routing.models`` (``domain/smart_routing.py``).
- ``LiveAlertSource`` (``alerts.py``): the client's live alerts read (no
  decision/sync capability).

Core asks the deployment's (or the named tenant's) pack for them through
``client_extensions(tenant).get(...)``.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from control_plane.features.field_insights.domain.alert_poll_models import (
    NormalizedAlert,
    PollPageResult,
)
from control_plane.features.field_insights.domain.smart_routing import (
    HcpDetail,
    SiteDetail,
    TerritoryEntity,
    UnmappedItem,
)


class HcpDirectorySource(ABC):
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


class SmartRoutingSource(ABC):
    """Tenant data layer for the Territory Map feature.

    All ``*_user_id`` arguments are the rep's resolved internal user id; the
    provider is responsible for scoping every query to that rep's current
    alignment. Detail and plan lookups must reject ids outside the rep's
    territory (the service surfaces this as a ``403``); :meth:`is_in_territory`
    is the authorization helper used for that check.
    """

    @abstractmethod
    def get_routing_config(self) -> dict:
        """Return the tenant's ``smart_routing`` config block (radius, caps,
        score weights, …)."""
        ...

    @abstractmethod
    async def get_territory(
        self,
        rep_user_id: str,
        lat: float,
        lng: float,
        radius_miles: float,
        filter: Optional[str],
    ) -> list[TerritoryEntity]:
        """Return aligned territory entities within ``radius_miles`` of the
        origin, optionally narrowed by ``filter`` (``dep`` / ``call_plan`` /
        ``type:site`` / ``type:hcp``)."""
        ...

    @abstractmethod
    async def get_hcp_detail(
        self, rep_user_id: str, provider_id: str
    ) -> Optional[HcpDetail]:
        """Return the HCP detail card, or ``None`` if not found. Must reject
        HCPs outside the rep's alignment (caller maps this to ``403``)."""
        ...

    @abstractmethod
    async def get_site_detail(
        self, rep_user_id: str, provider_id: str
    ) -> Optional[SiteDetail]:
        """Return the site detail card, or ``None`` if not found. Must reject
        sites outside the rep's alignment (caller maps this to ``403``)."""
        ...

    @abstractmethod
    async def get_plan_candidates(
        self,
        rep_user_id: str,
        lat: float,
        lng: float,
        radius_miles: float,
        max_stops: int,
        filter: Optional[str],
        pin_ids: Optional[list[str]],
    ) -> list[TerritoryEntity]:
        """Return the candidate entities for plan-my-day routing — either the
        explicit ``pin_ids`` (rejecting any outside alignment) or the top
        in-radius candidates matching ``filter``, capped for the route matrix."""
        ...

    @abstractmethod
    def is_in_territory(self, rep_user_id: str, pin_id: str) -> bool:
        """Authorization helper: is ``pin_id`` in the rep's current alignment?"""
        ...

    @abstractmethod
    def score_factors(self, entity: TerritoryEntity) -> dict[str, float]:
        """Return the per-factor score inputs (each normalized ``0..1``) for an
        entity — e.g. ``{"dep": .., "call_plan": ..}`` (proximity is added by the
        service). The service combines these with the configured weights."""
        ...

    @abstractmethod
    def score_reasons(self, entity: TerritoryEntity) -> list[str]:
        """Return the human-readable "why this stop" chips for an entity (e.g.
        ``["DEP", "Call Plan", "No visits"]``). Independent of the numeric
        :meth:`score_factors`; the service places these on a pin's / stop's
        ``reasons`` field."""
        ...

    @abstractmethod
    async def get_unmapped_items(self, rep_user_id: str) -> list[UnmappedItem]:
        """Return the rep's aligned entities that cannot be placed on the map
        (no usable coordinate). These are a coverage caveat surfaced in the
        territory ``unmapped_items`` — a *separate* population from the in-radius
        mapped pins, so a missing target is never silent."""
        ...

    def detail_url(self, pin_type: str, provider_id: str) -> str:
        """FE detail target for a pin tap (``pin_type`` is ``"hcp"`` or ``"site"``).

        Default: the shared territory detail route. A tenant whose pin detail is
        rendered by an existing surface (e.g. an HCP/account flashcard) overrides
        this to point there — the pin's ``provider_id`` is passed through as the
        id, so it must match that surface's id."""
        return f"/api/v2/territory/{pin_type}/{provider_id}"


class LiveAlertSource(ABC):
    """Tenant data layer for pulling + normalizing alerts from an external
    source (e.g. a client's alerts API)."""

    @abstractmethod
    async def poll_page(self, since, page: int, limit: int) -> PollPageResult:
        """Fetch one page of raw records created on/after `since`."""
        ...

    @abstractmethod
    def normalize(self, raw_record: dict) -> NormalizedAlert:
        """Map one raw source record into the canonical shape. Raise on a
        record that can't be mapped — callers skip it rather than fail the
        whole live read."""
        ...
