"""
v2 HCP Directory response models.

Tenant-agnostic: all tenant-specific metrics live in ``tenant_metrics``
instead of hardcoded fields like ``benlysta_sc`` or ``actemra_target_flag``.
"""

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from libs.data_models.hcp.hcp_models import (
    HCPPublicationSummary,
    HCPCrmLinkData,
    SitePublicationSummary,
)


class TenantMetric(BaseModel):
    metric_name: str
    metric_key: str
    metric_value: Optional[Union[int, float, str, bool]] = None
    metric_category: str
    # Optional ordering within a card section. Tenant config may assign gap-of-10
    # values (10, 20, 30...). Entries without ``order`` fall back to their existing
    # array position via a stable sort, so this is fully backward compatible.
    order: Optional[int] = None
    # Optional sub-grouping WITHIN a section, e.g. one brand of a multi-brand card
    # ("inlexzo" / "erleada"). ``metric_group`` is the stable key a client can tab or
    # filter on and ``metric_group_label`` its display text. Both are null for an
    # ungrouped tile, so existing consumers see two extra null keys and nothing else.
    # Tiles of one group are contiguous and in ``order``, so first-seen order is the tab
    # order. The section title stays generic; the group carries the brand.
    metric_group: Optional[str] = None
    metric_group_label: Optional[str] = None


class CardSection(BaseModel):
    """
    One ordered section of an HCP/account detail card.

    The section ``order`` (gap-of-10 convention: 10, 20, 30...) lets the backend
    drive the card layout from tenant config instead of the frontend hardcoding it.
    A section carries either a static ``fields`` payload (e.g. profile/identity info)
    or a ``metrics`` payload (the tenant metrics that belong to it), not both.
    """

    type: str
    order: int
    title: Optional[str] = None
    fields: Optional[Dict[str, Any]] = None
    metrics: Optional[List["TenantMetric"]] = None


class ListTab(BaseModel):
    """One flashcard list-view tab (e.g. 'My alignment', 'All').

    Backend-config-driven so the tab set — and which ``view_scope`` each maps to —
    is tenant controlled instead of hardcoded in the frontend. The list response
    returns these pre-sorted ascending by ``order`` (gap-of-10 convention).
    """

    scope: str
    label: str
    order: Optional[int] = None


class ListFilter(BaseModel):
    """One flashcard list-view filter (e.g. 'DEP Target', 'Specialty').

    Provisioned exactly like :class:`ListTab` — backend-config-driven, returned
    pre-sorted ascending by ``order`` — so the frontend renders one filter bar off
    the descriptor list instead of hardcoding a chip per tenant feature.

    ``scopes`` is the load-bearing field: it lists the ``view_scope`` values in
    which the filter is *defined*. The targeting filters read
    ``field_hcp_alignment``, which is only joined for the alignment scopes — on the
    "All" tab there is no alignment row, so DEP / Call Plan are **undefined rather
    than false**. The frontend shows only the filters whose ``scopes`` include the
    active tab; the API independently rejects the rest (the backend stays
    authoritative regardless of which build the rep is running).

    ``options_endpoint`` is set only for ``select`` filters whose values are
    data-driven (specialty). Boolean and number filters need no options.
    """

    key: str
    label: str
    type: str
    scopes: List[str] = Field(default_factory=list)
    order: Optional[int] = None
    options_endpoint: Optional[str] = None


class AddressV2(BaseModel):
    address_1: str = ""
    address_2: str = ""
    city: str = ""
    state: str = ""
    zip: str = ""


class SiteAddressV2(AddressV2):
    latitude: Optional[float] = None
    longitude: Optional[float] = None


class EcosystemV2(BaseModel):
    code: str = ""
    name: str = ""


# --- HCP models ---


class HCPSiteInfoV2(BaseModel):
    site_provider_id: Optional[int] = None
    site_name: str = ""
    site_address: AddressV2 = Field(default_factory=AddressV2)


class HCPDetailResponseV2(BaseModel):
    hcp_provider_id: int
    hcp_name: str
    hcp_first_name: str = ""
    hcp_last_name: str = ""
    primary_specialty: str = ""
    secondary_specialty: str = ""
    hcp_npi_number: Optional[int] = None
    hcp_type: str = ""
    hcp_sub_type: str = ""
    hcp_gender: str = ""
    hcp_years_in_practice: Optional[int] = None
    hcp_personas: str = ""
    hcp_address: AddressV2 = Field(default_factory=AddressV2)
    ecosystem: EcosystemV2 = Field(default_factory=EcosystemV2)
    site_info: HCPSiteInfoV2 = Field(default_factory=HCPSiteInfoV2)
    primary_drivers: List[str] = Field(default_factory=list)
    barriers: List[str] = Field(default_factory=list)
    has_interaction_history: bool = False
    publication_summary: Optional[HCPPublicationSummary] = None
    crm_link: HCPCrmLinkData = Field(default_factory=HCPCrmLinkData)
    tenant_metrics: List[TenantMetric] = Field(default_factory=list)
    # Additive: backend-config-driven, ordered card sections. All flat fields above
    # remain populated as before; ``sections`` is purely additive layout metadata.
    sections: List[CardSection] = Field(default_factory=list)


class HCPListItemV2(BaseModel):
    hcp_provider_id: int
    hcp_name: str
    hcp_first_name: Optional[str] = None
    hcp_last_name: Optional[str] = None
    primary_specialty: Optional[str] = None
    site_name: Optional[str] = None
    last_interaction_date: Optional[str] = None
    publication_count: Optional[int] = None
    # Targeting flags, aggregated across the rep's current alignment rows the same
    # way the territory map aggregates them (bool_or over COALESCE(flag, FALSE)) so
    # the directory and the map never disagree about the same HCP. None outside the
    # alignment scopes, where there is no alignment row and the flags are undefined
    # rather than false.
    dep_target: Optional[bool] = None
    call_plan_target: Optional[bool] = None


class ConnectedHCO(BaseModel):
    """The HCP's primary affiliated HCO (site), returned alongside HCP search hits."""

    site_provider_id: Optional[int] = None
    site_name: Optional[str] = None
    site_address: AddressV2 = Field(default_factory=AddressV2)
    site_type: Optional[str] = None


class AlignmentHCPListItem(BaseModel):
    """HCP result row for the alignment-scoped ``/v2/alignments`` search."""

    hcp_provider_id: int
    hcp_name: str
    hcp_first_name: Optional[str] = None
    hcp_last_name: Optional[str] = None
    primary_specialty: Optional[str] = None
    connected_hco: Optional[ConnectedHCO] = None


# --- Site models ---


class SiteCorpInfoV2(BaseModel):
    corp_provider_id: Optional[int] = None
    corp_name: str = ""
    corp_address: AddressV2 = Field(default_factory=AddressV2)
    corp_type: Optional[str] = None
    corp_sub_type: Optional[str] = None


class RelatedAccount(BaseModel):
    """One node in the account's hierarchy — an ancestor, or the account itself.

    ``is_self`` marks the row for the account currently being viewed, so the card
    can render it as "you are here" rather than as another parent. Additive and
    optional: a client that ignores it just sees one more node at its own level.
    """

    source_site_id: Optional[str] = None
    site_name: Optional[str] = None
    site_type: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    hcp_count: Optional[int] = None
    is_self: bool = False


class RelatedAccountLevel(BaseModel):
    """One affiliation level (e.g. 'L3') and its ranked list of parent accounts."""

    level: str
    accounts: List[RelatedAccount] = Field(default_factory=list)


class SiteDetailResponseV2(BaseModel):
    site_provider_id: int
    site_name: str = ""
    site_type: Optional[str] = None
    site_sub_type: Optional[str] = None
    site_address: SiteAddressV2 = Field(default_factory=SiteAddressV2)
    ecosystem: EcosystemV2 = Field(default_factory=EcosystemV2)
    corp_info: SiteCorpInfoV2 = Field(default_factory=SiteCorpInfoV2)
    account_priority: Optional[str] = None
    total_number_of_hcp: Optional[int] = None
    hcps: Dict[str, int] = Field(default_factory=dict)
    publication_summary: Optional[SitePublicationSummary] = None
    tenant_metrics: List[TenantMetric] = Field(default_factory=list)
    # Additive: the account's hierarchy — the account itself at its own derived
    # level (``is_self``) plus its ancestor accounts, grouped by level. Empty when
    # the tenant has no affiliation hierarchy (e.g. non-J&J tenants) and when the
    # account has neither a corporate parent nor any affiliation edge to derive a
    # level from — never breaks the response.
    related_accounts: Optional[List[RelatedAccountLevel]] = Field(default_factory=list)
    # Additive: backend-config-driven, ordered card sections. All flat fields above
    # remain populated as before; ``sections`` is purely additive layout metadata.
    sections: List[CardSection] = Field(default_factory=list)


class SiteListItemV2(BaseModel):
    site_provider_id: int
    site_name: str = ""
    site_address: AddressV2 = Field(default_factory=AddressV2)
    site_type: Optional[str] = None
    site_sub_type: Optional[str] = None
    corp_name: Optional[str] = None
    account_priority: Optional[str] = None
    total_number_of_hcp: Optional[int] = None
    publication_count: Optional[int] = None
    tenant_metrics: List[TenantMetric] = Field(default_factory=list)


class AlignmentHCOListItem(BaseModel):
    """HCO (site) result row for the alignment-scoped ``/v2/alignments`` search."""

    site_provider_id: int
    site_name: str = ""
    site_address: AddressV2 = Field(default_factory=AddressV2)
    site_type: Optional[str] = None
    site_sub_type: Optional[str] = None
    corp_name: Optional[str] = None
    account_priority: Optional[str] = None
    total_number_of_hcp: Optional[int] = None
