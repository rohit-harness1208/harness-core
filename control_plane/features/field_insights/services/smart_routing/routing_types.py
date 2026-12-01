"""Routing-only value objects for :class:`GoogleRoutingService`.

These types are local to the routing service (Agent B's scope). They are
deliberately *not* part of the cross-cutting ``map_card`` contract in
``smart_routing.models`` — only :class:`~smart_routing.models.GeoPoint` (aliased
here as :data:`Coord`) and :class:`~smart_routing.models.RouteGeometry` are
reused from there.

The service speaks in these primitives (drive-time legs, optimized stop order);
the Smart Routing service layer (Agent D) maps them onto the public
:class:`~smart_routing.models.Itinerary` / :class:`~smart_routing.models.Pin`
shapes.

All types are immutable (``frozen=True``).

Copied from ``smart_routing/services/routing_types.py``. Unchanged.
The card models are field insights' copy (``domain/smart_routing.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from control_plane.features.field_insights.domain.smart_routing import (
    GeoPoint,
    RouteGeometry,
)

# A coordinate is exactly Agent A's ``GeoPoint`` (``latitude`` / ``longitude``).
# Aliased so the routing service's signatures read in routing terms while
# staying byte-identical to the shared contract.
Coord = GeoPoint

__all__ = [
    "Coord",
    "Stop",
    "Leg",
    "OptimizedRoute",
    "RoutingUnavailable",
]


@dataclass(frozen=True)
class Stop:
    """A waypoint to visit on an optimized route.

    ``ref`` is an opaque caller-supplied id (e.g. a ``pin_id``) carried through
    untouched so the caller can map an optimized index back to its entity. The
    service never interprets it.
    """

    coord: Coord
    ref: Optional[str] = None


@dataclass(frozen=True)
class Leg:
    """One driving leg of a matrix/route response.

    * ``dest_index`` — index of the destination this leg reaches (for
      :meth:`GoogleRoutingService.route_matrix`, the position in the
      ``destinations`` list; for a route, the leg's ordinal).
    * ``duration_s`` — driving duration in seconds (traffic-aware when requested).
    * ``distance_m`` — driving distance in meters.
    * ``condition`` — Google's route condition (e.g. ``"ROUTE_EXISTS"``), when
      reported.
    * ``geometry`` — per-leg road-following ``LineString`` (``[lng, lat]``), when
      the route response includes leg polylines. Lets the caller draw the
      open-ended path from the *forward* legs only, dropping the round-trip
      return leg that the full-route polyline carries.
    """

    dest_index: int
    duration_s: float
    distance_m: float
    condition: Optional[str] = None
    geometry: Optional[RouteGeometry] = None


@dataclass(frozen=True)
class OptimizedRoute:
    """Result of a single ``computeRoutes`` + ``optimizeWaypointOrder`` call.

    * ``ordered_stop_indices`` — the optimized visit order as indices into the
      ``stops`` list passed to :meth:`GoogleRoutingService.optimize_route`
      (Google's ``optimizedIntermediateWaypointIndex``).
    * ``legs`` — per-leg drive metrics in traversal order (origin→stop₁→…→dest).
    * ``total_duration_s`` / ``total_distance_m`` — route totals.
    * ``route_geometry`` — GeoJSON ``LineString`` of the full route, ``[lng, lat]``
      ordered, for the FE to draw the dashed route (``None`` if Google omitted it).
    """

    ordered_stop_indices: list[int]
    legs: list[Leg] = field(default_factory=list)
    total_duration_s: float = 0.0
    total_distance_m: float = 0.0
    route_geometry: Optional[RouteGeometry] = None


class RoutingUnavailable(Exception):
    """Raised when a Google Maps call cannot be completed.

    The service raises this on timeout, transport error, non-2xx HTTP status, or
    an unparseable / error response body — i.e. anything that prevents returning
    a usable result. The Smart Routing service layer (Agent D) catches it to
    degrade gracefully to straight-line distance and set ``routing_degraded=true``
    on the itinerary.

    Note: a *successful* call that simply finds nothing (e.g. geocode with no
    match) is **not** an error — :meth:`GoogleRoutingService.geocode` returns
    ``None`` for that case.

    Attributes:
        operation: Which call failed (``"geocode"`` / ``"route_matrix"`` /
            ``"optimize_route"``).
        status_code: HTTP status, when the failure was an HTTP error response.
    """

    def __init__(
        self,
        message: str,
        *,
        operation: Optional[str] = None,
        status_code: Optional[int] = None,
    ):
        super().__init__(message)
        self.operation = operation
        self.status_code = status_code

    def __str__(self) -> str:
        base = super().__str__()
        parts = []
        if self.operation:
            parts.append(f"op={self.operation}")
        if self.status_code is not None:
            parts.append(f"status={self.status_code}")
        suffix = f" ({', '.join(parts)})" if parts else ""
        return f"RoutingUnavailable: {base}{suffix}"
