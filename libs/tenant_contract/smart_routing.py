"""Abstract interface for tenant-specific Smart Routing (Territory Map) data access.

Each tenant implements :class:`SmartRoutingProvider` to surface its aligned
territory (HCPs + sites) from its own data layer. The provider returns the
*pre-Google* :class:`~smart_routing.models.TerritoryEntity` shape — straight-line
distance only; the shared Smart Routing service adds driving time, the composite
score, and clustering before emitting ``map_card`` payloads.

This module is tenant-neutral: it imports no tenant code and carries no ClientA
specifics. Concrete providers are resolved by
``libs.tenant_contract.registry.get_smart_routing_provider``.
"""

from abc import ABC, abstractmethod
from typing import Optional

from smart_routing.models import (
    HcpDetail,
    SiteDetail,
    TerritoryEntity,
    UnmappedItem,
)


class SmartRoutingProvider(ABC):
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
