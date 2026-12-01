"""Pure geometry / Google-Maps-URL helpers for the Smart Routing service.

Tenant-agnostic and dependency-free (stdlib ``math`` only). These functions are
the small primitives the ``SmartRoutingService`` uses to build distances,
deep-links, and route geometry — kept here so the service module stays focused
on orchestration and so each helper is trivially unit-testable.

Coordinates are decimal degrees; distances miles; geometry is GeoJSON
``[lng, lat]`` ordered (matching :class:`~smart_routing.models.RouteGeometry`).

Copied from ``smart_routing/services/geo.py``. Changes: imports point at this feature's copies.
The card models are field insights' copy (``domain/smart_routing.py``).
"""

from __future__ import annotations

import math
from typing import Iterable

from control_plane.features.field_insights.domain.smart_routing import RouteGeometry
from control_plane.features.field_insights.services.smart_routing.routing_types import (
    Coord,
)

# Mean Earth radius in miles (matches the ClientA provider's mapping module so the
# service and provider agree on straight-line distance).
EARTH_RADIUS_MI = 3959.0
_METERS_PER_MILE = 1609.344

_MAPS_DIR_BASE = "https://www.google.com/maps/dir/?api=1"


def haversine_miles(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Great-circle distance in miles between two coordinates."""
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = rlat2 - rlat1
    dlng = math.radians(lng2 - lng1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlng / 2) ** 2
    )
    return EARTH_RADIUS_MI * 2 * math.asin(math.sqrt(a))


def meters_to_miles(meters: float) -> float:
    """Convert a metric distance (Google returns meters) to miles."""
    return float(meters) / _METERS_PER_MILE


def nav_url(lat: float, lng: float) -> str:
    """Free Google Maps directions deep-link to a single destination coord."""
    return f"{_MAPS_DIR_BASE}&destination={lat},{lng}"


def directions_url(origin: Coord, ordered: Iterable[tuple[float, float]]) -> str | None:
    """Multi-stop Google Maps directions deep-link for an **open-ended** route.

    ``origin`` → intermediate ``waypoints`` → the final stop as the
    ``destination`` (the day ends at the last stop — no return to origin). Each
    ``ordered`` item is a ``(lat, lng)`` pair in visit order. Returns ``None``
    when there are no stops.
    """
    points = list(ordered)
    if not points:
        return None
    destination = points[-1]
    waypoints = points[:-1]
    url = f"{_MAPS_DIR_BASE}&origin={origin.latitude},{origin.longitude}"
    if waypoints:
        joined = "|".join(f"{lat},{lng}" for lat, lng in waypoints)
        url += f"&waypoints={joined}"
    url += f"&destination={destination[0]},{destination[1]}&travelmode=driving"
    return url


def line_string(origin: Coord, ordered: Iterable[tuple[float, float]]) -> RouteGeometry:
    """GeoJSON ``LineString`` (``[lng, lat]``) from ``origin`` through the ordered
    stops — open-ended (ends at the last stop, no return leg)."""
    coordinates: list[list[float]] = [[origin.longitude, origin.latitude]]
    for lat, lng in ordered:
        coordinates.append([lng, lat])
    return RouteGeometry(coordinates=coordinates)
