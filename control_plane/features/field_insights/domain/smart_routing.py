"""Pydantic models for the Smart Routing ``map_card`` payloads.

These models are the cross-cutting contract for the Territory Map feature. They
are serialized identically on two delivery paths (see
``docs-understanding/smart-routing/smart-routing-api-stubs.md``):

* **REST** — returned as the ``message`` object inside the ``{code, success,
  message}`` envelope.
* **Agent stream** — returned under ``extra_kwargs.map_card`` by the agent tools
  and re-emitted as a dedicated ``map_card`` SSE event.

Both paths carry the *same* inner card object, discriminated by its ``type``
field (``territory_map`` | ``hcp_detail`` | ``site_detail`` | ``itinerary``) —
the analogue of the existing chart feature's ``chart_type``.

Design rules baked in here:

* **Immutable** — every model is ``frozen=True``; build a new object instead of
  mutating.
* **Strict** — every model is ``extra="forbid"``; unknown / misspelled keys fail
  loudly at the boundary instead of being silently dropped (these models are the
  contract the FE and Agents B–G construct against).
* **``pin_id``** is the one canonical id everywhere: ``"<pin_type>:<provider_id>"``
  (see :func:`make_pin_id` / :func:`parse_pin_id`).
* **Flags are independent** — ``dep`` / ``call_plan`` are never pre-combined; the
  frontend composes the badge UI.

No tenant-specific logic lives in this module.

Copied from ``smart_routing/models.py``. Unchanged. Core and the client packs
(through ``control_plane.sdk``) use these classes; the old clients' providers,
still plugged in through the temporary legacy adapters, return the old classes,
which the adapters rebuild as these (same fields and values).
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

# A numeric value that may legitimately arrive as either an int or a float
# (e.g. metric values: ``8`` vs ``42.5``). Declared int-first so whole numbers
# round-trip as ints rather than being coerced to ``8.0``.
Number = Union[int, float]

PinType = Literal["site", "hcp", "cluster"]


# ---------------------------------------------------------------------------
# pin_id helpers
# ---------------------------------------------------------------------------
def make_pin_id(pin_type: str, provider_id: str) -> str:
    """Build the canonical ``pin_id`` (``"<pin_type>:<provider_id>"``).

    Example: ``make_pin_id("hcp", "7283663") == "hcp:7283663"``.
    """
    pin_type = str(pin_type).strip()
    provider_id = str(provider_id).strip()
    if not pin_type or not provider_id:
        raise ValueError("pin_type and provider_id are both required")
    return f"{pin_type}:{provider_id}"


def parse_pin_id(pin_id: str) -> tuple[str, str]:
    """Split a canonical ``pin_id`` into ``(pin_type, provider_id)``.

    Inverse of :func:`make_pin_id`. The provider id may itself contain ``:``
    (only the first separator is significant).
    """
    raw = str(pin_id).strip()
    pin_type, sep, provider_id = raw.partition(":")
    if not sep or not pin_type or not provider_id:
        raise ValueError(
            f"malformed pin_id: {pin_id!r} (expected '<pin_type>:<provider_id>')"
        )
    return pin_type, provider_id


# ---------------------------------------------------------------------------
# Base model — frozen / immutable for every payload type
# ---------------------------------------------------------------------------
class _Frozen(BaseModel):
    """Shared config for all Smart Routing models.

    * ``frozen=True`` — immutable; build a new object instead of mutating.
    * ``extra="forbid"`` — these models *are* the FE / cross-agent contract, so
      unknown or misspelled keys fail loudly at the boundary rather than being
      silently dropped.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


# ---------------------------------------------------------------------------
# Geometry / shared value objects
# ---------------------------------------------------------------------------
class GeoPoint(_Frozen):
    """A bare coordinate (used in directives and cluster bounds)."""

    latitude: float
    longitude: float


class MapCenter(_Frozen):
    """The map origin, optionally labelled (e.g. ``"Your Location"``)."""

    latitude: float
    longitude: float
    label: Optional[str] = None


class Bounds(_Frozen):
    """A NE/SW bounding box (cluster extent)."""

    ne: GeoPoint
    sw: GeoPoint


class Label(_Frozen):
    """A pin's display label: a primary line and an optional secondary line."""

    primary: str
    secondary: Optional[str] = None


class Flags(_Frozen):
    """Independent badge flags for a pin/entity. The FE composes the badges.

    ``dep`` / ``call_plan`` are plain booleans (the scored/prioritized signals
    that survive the simplified model).
    """

    dep: bool = False
    call_plan: bool = False


# ---------------------------------------------------------------------------
# Territory map (type == "territory_map")
# ---------------------------------------------------------------------------
class SitePreview(_Frozen):
    """Compact site info shown on a territory pin before opening detail."""

    site_type: Optional[str] = None
    address: Optional[str] = None
    hcp_count: Optional[int] = None
    target_count: Optional[int] = None


class HcpPreview(_Frozen):
    """Compact HCP info shown on a territory pin before opening detail."""

    primary_specialty: Optional[str] = None
    site_name: Optional[str] = None
    last_interaction_date: Optional[date] = None
    days_since_last_visit: Optional[int] = None


class SitePin(_Frozen):
    """A site marker on the territory map."""

    pin_type: Literal["site"] = "site"
    pin_id: str
    provider_id: str
    latitude: float
    longitude: float
    label: Label
    flags: Flags = Field(default_factory=Flags)
    distance_miles: Optional[float] = None
    score: Optional[float] = None
    reasons: list[str] = Field(default_factory=list)
    preview: Optional[SitePreview] = None
    nav_url: Optional[str] = None
    detail_url: Optional[str] = None


class HcpPin(_Frozen):
    """An HCP marker on the territory map."""

    pin_type: Literal["hcp"] = "hcp"
    pin_id: str
    provider_id: str
    latitude: float
    longitude: float
    label: Label
    flags: Flags = Field(default_factory=Flags)
    distance_miles: Optional[float] = None
    score: Optional[float] = None
    reasons: list[str] = Field(default_factory=list)
    preview: Optional[HcpPreview] = None
    nav_url: Optional[str] = None
    detail_url: Optional[str] = None


class ClusterPin(_Frozen):
    """A clustered marker standing in for ``count`` collapsed pins."""

    pin_type: Literal["cluster"] = "cluster"
    pin_id: str
    latitude: float
    longitude: float
    count: int
    label: Label
    bounds: Optional[Bounds] = None


# Discriminated union over the marker's ``pin_type``.
Pin = Annotated[
    Union[SitePin, HcpPin, ClusterPin],
    Field(discriminator="pin_type"),
]


class UnmappedItem(_Frozen):
    """An aligned entity excluded from the map (e.g. missing coordinates)."""

    pin_type: Literal["site", "hcp"]
    provider_id: str
    name: str
    reason: str


class MapDirective(_Frozen):
    """Map-movement instruction carried on an agent-driven card.

    Actions: ``focus`` · ``highlight`` · ``draw_route`` · ``open_detail`` — all
    target ``pin_id``s.
    """

    action: Literal["focus", "highlight", "draw_route", "open_detail"]
    pin_ids: list[str] = Field(default_factory=list)
    center: Optional[GeoPoint] = None
    zoom: Optional[int] = None


class TerritoryMap(_Frozen):
    """The territory map card (``type == "territory_map"``).

    Serves both the REST ``/territory`` response (carries ``map_center`` /
    ``unmapped_items``) and the agent-tool result (carries a ``directive`` and
    the focused ``pins``); contextual fields are optional so a single model
    covers both shapes. No header counts — the FE derives any display totals it
    needs from ``pins`` / ``unmapped_items``.
    """

    type: Literal["territory_map"] = "territory_map"
    map_center: Optional[MapCenter] = None
    radius_miles: Optional[float] = None
    unmapped_items: list[UnmappedItem] = Field(default_factory=list)
    directive: Optional[MapDirective] = None
    pins: list[Pin] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# HCP detail (type == "hcp_detail")
# ---------------------------------------------------------------------------
class HcpDetail(_Frozen):
    """The HCP detail card (``type == "hcp_detail"``).

    A thin pointer: identity + coords + flags + a map ``directive``. The FE
    renders the full HCP flashcard (engagement, script battle, affiliation,
    metrics) from ``provider_id`` — this card only locates the pin.
    """

    type: Literal["hcp_detail"] = "hcp_detail"
    pin_id: str
    provider_id: str
    name: str
    primary_specialty: Optional[str] = None
    affiliated_account: Optional[str] = None
    flags: Flags = Field(default_factory=Flags)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    nav_url: Optional[str] = None
    directive: Optional[MapDirective] = None


# ---------------------------------------------------------------------------
# Site detail (type == "site_detail")
# ---------------------------------------------------------------------------
class SiteDetail(_Frozen):
    """The site detail card (``type == "site_detail"``).

    A thin pointer mirroring :class:`HcpDetail`: identity + coords + flags + a
    map ``directive``. The FE renders the full account flashcard (affiliated
    HCPs, Rx metrics) from ``provider_id`` — this card only locates the pin.
    """

    type: Literal["site_detail"] = "site_detail"
    pin_id: str
    provider_id: str
    site_name: str
    site_type: Optional[str] = None
    flags: Flags = Field(default_factory=Flags)
    address: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    nav_url: Optional[str] = None
    directive: Optional[MapDirective] = None


# ---------------------------------------------------------------------------
# Itinerary / plan-my-day (type == "itinerary")
# ---------------------------------------------------------------------------
class ItineraryTotals(_Frozen):
    """Roll-up totals for a planned route."""

    stops: int
    drive_miles: Optional[float] = None
    est_minutes: Optional[Number] = None


class ItineraryStop(_Frozen):
    """One ordered stop on the planned route."""

    order: int
    pin_id: str
    pin_type: Literal["site", "hcp"]
    provider_id: str
    name: str
    secondary: Optional[str] = None
    affiliated_account: Optional[str] = None
    leg_miles: Optional[float] = None
    cumulative_miles: Optional[float] = None
    reasons: list[str] = Field(default_factory=list)
    latitude: float
    longitude: float


class RouteGeometry(_Frozen):
    """GeoJSON ``LineString`` of the route, ``[lng, lat]`` ordered."""

    type: Literal["LineString"] = "LineString"
    coordinates: list[list[float]] = Field(default_factory=list)


class Itinerary(_Frozen):
    """The plan-my-day itinerary card (``type == "itinerary"``)."""

    type: Literal["itinerary"] = "itinerary"
    totals: ItineraryTotals
    ordering: Optional[str] = None
    routing_degraded: bool = False
    stops: list[ItineraryStop] = Field(default_factory=list)
    route_geometry: Optional[RouteGeometry] = None
    directions_url: Optional[str] = None
    directive: Optional[MapDirective] = None


# ---------------------------------------------------------------------------
# Discriminated union over the card ``type``
# ---------------------------------------------------------------------------
MapCard = Annotated[
    Union[TerritoryMap, HcpDetail, SiteDetail, Itinerary],
    Field(discriminator="type"),
]

# Use to parse/validate an arbitrary ``map_card`` dict into the right model:
#   card = MapCardAdapter.validate_python(payload)
MapCardAdapter: TypeAdapter[MapCard] = TypeAdapter(MapCard)


# ---------------------------------------------------------------------------
# Internal pre-Google entity (provider output before the service enriches it)
# ---------------------------------------------------------------------------
class TerritoryEntity(_Frozen):
    """A territory entity as returned by a :class:`SmartRoutingProvider`.

    This is the *pre-Google* shape: straight-line distance only, no driving
    time, no final score, no clustering. The Smart Routing service (Agent D)
    enriches it into a :class:`Pin` by adding driving time, the composite score,
    and clustering. ``last_visit_date`` feeds the ``No visits`` reason chip.
    """

    pin_id: str
    pin_type: Literal["site", "hcp"]
    provider_id: str
    lat: float
    lng: float
    label: Label
    flags: Flags = Field(default_factory=Flags)
    last_visit_date: Optional[date] = None
    straight_line_mi: Optional[float] = None
    affiliated_account: Optional[str] = None
    target_count: Optional[int] = None
