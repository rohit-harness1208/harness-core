"""Tenant-agnostic wrapper over Google Maps Platform.

:class:`GoogleRoutingService` is the **only** module in the codebase that talks
to Google. Everything else (providers, the Smart Routing service layer, the
agent tools) goes through this interface, so the Google dependency — keys,
endpoints, request shaping, error handling — is isolated in one place.

Three calls, all **API-key auth** (validated against the provisioned backend key
2026-06-30; see ``docs-understanding/smart-routing/06-google-maps-integration.md``):

* :meth:`geocode` — Geocoding API; destination text → coordinate.
* :meth:`route_matrix` — Routes API ``computeRouteMatrix`` (optionally
  traffic-aware); one origin → many destinations drive-time/distance legs.
* :meth:`optimize_route` — Routes API ``computeRoutes`` with
  ``optimizeWaypointOrder=true``; one call returns the optimized stop order,
  per-leg metrics, totals, and a GeoJSON route polyline.

The Route Optimization API (``optimizeTours``, OAuth/VRP) is **deliberately not
used** — waypoint optimization above covers the single-rep day route.

Failure contract: construction **never fails** on a missing key — DB-only
endpoints/tools must work without a Google key. The key requirement is **deferred
to the actual network call**: every call raises a typed
:class:`RoutingUnavailable` on a missing key, timeout, transport error, non-2xx
status, or an error/empty response body, so the service layer (Agent D) can
degrade to straight-line distance. A successful call that simply finds nothing
(geocode miss) returns ``None`` instead — that is not an error.

Copied from ``smart_routing/services/google_routing_service.py``. Changes: the API key comes from Settings ``maps.google_backend_api_key`` (``GOOGLE_MAPS_BACKEND_API_KEY``, read raw and per construction, as the old ``os.environ.get``).
The card models are field insights' copy (``domain/smart_routing.py``).
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import aiohttp
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.features.field_insights.domain.smart_routing import RouteGeometry
from control_plane.features.field_insights.services.smart_routing.routing_types import (
    Coord,
    Leg,
    OptimizedRoute,
    RoutingUnavailable,
    Stop,
)

logger = get_logger(__name__)


def _env_api_key() -> Optional[str]:
    """``GOOGLE_MAPS_BACKEND_API_KEY`` as set (was ``os.environ.get``)."""
    secret = get_settings().maps.google_backend_api_key
    return secret.get_secret_value() if secret is not None else None


def _parse_duration_seconds(value: Any) -> float:
    """Parse a Google duration (``"360s"`` or a number) into float seconds."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.endswith("s"):
        text = text[:-1]
    try:
        return float(text)
    except ValueError:
        return 0.0


def _to_float(value: Any) -> float:
    """Best-effort float coercion, defaulting to ``0.0`` for missing values."""
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


class GoogleRoutingService:
    """Async, mockable, fail-fast client for the Google Maps Platform calls.

    Args:
        api_key: The backend Maps key. Falls back to the
            ``GOOGLE_MAPS_BACKEND_API_KEY`` environment variable when ``None``.
            A missing/blank key is tolerated at construction (stored as ``""``);
            the first network call then raises ``RoutingUnavailable``.
        timeout_ms: Default per-request timeout in milliseconds.
        geocode_timeout_ms: Override timeout for :meth:`geocode`.
        matrix_timeout_ms: Override timeout for :meth:`route_matrix` /
            :meth:`optimize_route`.
    """

    API_KEY_ENV = "GOOGLE_MAPS_BACKEND_API_KEY"

    GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"
    ROUTE_MATRIX_URL = (
        "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"
    )
    COMPUTE_ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"

    # computeRoutes allows up to 25 intermediate waypoints; computeRouteMatrix
    # allows up to 625 elements (origins × destinations).
    MAX_WAYPOINTS = 25
    MAX_MATRIX_DESTINATIONS = 625

    _MATRIX_FIELD_MASK = (
        "originIndex,destinationIndex,duration,distanceMeters,condition"
    )
    _ROUTES_FIELD_MASK = (
        "routes.optimizedIntermediateWaypointIndex,routes.legs,"
        "routes.duration,routes.distanceMeters,routes.polyline,"
        "routes.legs.polyline"
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        timeout_ms: int = 10_000,
        geocode_timeout_ms: Optional[int] = None,
        matrix_timeout_ms: Optional[int] = None,
    ) -> None:
        # Key-deferral: a missing/blank key does NOT fail construction, so DB-only
        # endpoints/tools (territory load, pin detail) work without a Google key.
        # The key is required only for the actual network calls (see _fetch_json),
        # which raise RoutingUnavailable so the service layer can degrade.
        key = api_key if api_key is not None else _env_api_key()
        self._api_key = str(key).strip() if key and str(key).strip() else ""
        self._timeout_ms = timeout_ms
        self._geocode_timeout_ms = geocode_timeout_ms or timeout_ms
        self._matrix_timeout_ms = matrix_timeout_ms or timeout_ms

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    async def geocode(self, query: str) -> Optional[Coord]:
        """Resolve a free-text location to a coordinate (Geocoding API).

        Returns ``None`` when Google finds no match (``ZERO_RESULTS``). Raises
        ``ValueError`` on an empty query and :class:`RoutingUnavailable` on any
        transport/HTTP/parse failure or non-success API status.
        """
        normalized = (query or "").strip()
        if not normalized:
            raise ValueError("geocode query must be a non-empty string")

        data = await self._fetch_json(
            "GET",
            self.GEOCODE_URL,
            operation="geocode",
            params={"address": normalized, "key": self._api_key},
            timeout_ms=self._geocode_timeout_ms,
        )
        if not isinstance(data, dict):
            raise RoutingUnavailable(
                "geocode returned an unexpected payload", operation="geocode"
            )

        status = data.get("status")
        if status == "ZERO_RESULTS":
            return None
        if status != "OK":
            raise RoutingUnavailable(
                f"geocode status {status}: {data.get('error_message', '')}".strip(),
                operation="geocode",
            )

        results = data.get("results") or []
        if not results:
            return None
        location = (results[0].get("geometry") or {}).get("location") or {}
        lat, lng = location.get("lat"), location.get("lng")
        if lat is None or lng is None:
            raise RoutingUnavailable(
                "geocode response missing location", operation="geocode"
            )
        return Coord(latitude=float(lat), longitude=float(lng))

    async def route_matrix(
        self,
        origin: Coord,
        destinations: list[Coord],
        traffic_aware: bool = True,
    ) -> list[Leg]:
        """Drive-time/distance from one origin to many destinations.

        Returns a list of :class:`Leg` ordered by ``dest_index`` (the position in
        ``destinations``). Destinations Google cannot reach (no duration) are
        omitted. Raises ``ValueError`` for empty / oversized input and
        :class:`RoutingUnavailable` on failure.
        """
        if not destinations:
            raise ValueError("route_matrix requires at least one destination")
        if len(destinations) > self.MAX_MATRIX_DESTINATIONS:
            raise ValueError(
                f"route_matrix supports at most {self.MAX_MATRIX_DESTINATIONS} "
                f"destinations, got {len(destinations)}"
            )

        body: dict[str, Any] = {
            "origins": [self._matrix_waypoint(origin)],
            "destinations": [self._matrix_waypoint(d) for d in destinations],
            "travelMode": "DRIVE",
        }
        if traffic_aware:
            body["routingPreference"] = "TRAFFIC_AWARE"

        data = await self._fetch_json(
            "POST",
            self.ROUTE_MATRIX_URL,
            operation="route_matrix",
            json_body=body,
            headers=self._routes_headers(self._MATRIX_FIELD_MASK),
            timeout_ms=self._matrix_timeout_ms,
        )
        if not isinstance(data, list):
            raise RoutingUnavailable(
                "route_matrix returned an unexpected payload",
                operation="route_matrix",
            )

        legs: list[Leg] = []
        for element in data:
            if not isinstance(element, dict):
                continue
            duration = element.get("duration")
            if duration is None:
                # Element carries an error status / ROUTE_NOT_FOUND — skip it.
                continue
            legs.append(
                Leg(
                    dest_index=int(element.get("destinationIndex", 0)),
                    duration_s=_parse_duration_seconds(duration),
                    distance_m=_to_float(element.get("distanceMeters")),
                    condition=element.get("condition"),
                )
            )
        legs.sort(key=lambda leg: leg.dest_index)
        return legs

    async def optimize_route(
        self,
        origin: Coord,
        stops: list[Stop],
        destination: Optional[Coord] = None,
    ) -> OptimizedRoute:
        """Optimized single-rep route in one ``computeRoutes`` call.

        ``origin`` → optimized ``stops`` (intermediates) → ``destination``. When
        ``destination`` is ``None`` the route is a **round trip back to
        ``origin``** — the generic wrapper default; pass an explicit
        ``destination`` to end elsewhere.

        NOTE on open-ended "plan my day": the service optimizes as a round trip and
        drops the return-to-origin leg (ends at the last stop). Google's
        ``optimizeWaypointOrder`` optimizes the *order* for that round trip, so the
        resulting open-ended order is a bounded approximation, not the true
        open-path optimum. A truly open-ended (free-endpoint) optimizer is the
        **Route Optimization API** — deferred (OAuth/VRP, out of v1 scope).

        Returns an :class:`OptimizedRoute` whose ``ordered_stop_indices`` index
        back into ``stops``. Raises ``ValueError`` for empty / oversized input
        and :class:`RoutingUnavailable` on failure or an empty route response.
        """
        if not stops and destination is None:
            raise ValueError(
                "optimize_route requires at least one stop or an explicit destination"
            )
        if len(stops) > self.MAX_WAYPOINTS:
            raise ValueError(
                f"optimize_route supports at most {self.MAX_WAYPOINTS} stops, "
                f"got {len(stops)}"
            )

        final_destination = destination if destination is not None else origin
        body: dict[str, Any] = {
            "origin": self._route_waypoint(origin),
            "destination": self._route_waypoint(final_destination),
            "travelMode": "DRIVE",
            "polylineEncoding": "GEO_JSON_LINESTRING",
        }
        if stops:
            body["intermediates"] = [self._route_waypoint(s.coord) for s in stops]
            body["optimizeWaypointOrder"] = True

        data = await self._fetch_json(
            "POST",
            self.COMPUTE_ROUTES_URL,
            operation="optimize_route",
            json_body=body,
            headers=self._routes_headers(self._ROUTES_FIELD_MASK),
            timeout_ms=self._matrix_timeout_ms,
        )
        routes = (data or {}).get("routes") if isinstance(data, dict) else None
        if not routes:
            raise RoutingUnavailable(
                "optimize_route returned no routes", operation="optimize_route"
            )

        route = routes[0]
        ordered = [
            int(i) for i in (route.get("optimizedIntermediateWaypointIndex") or [])
        ]
        legs = [
            Leg(
                dest_index=index,
                duration_s=_parse_duration_seconds(leg.get("duration")),
                distance_m=_to_float(leg.get("distanceMeters")),
                condition=None,
                geometry=self._parse_geometry(leg.get("polyline")),
            )
            for index, leg in enumerate(route.get("legs") or [])
        ]
        return OptimizedRoute(
            ordered_stop_indices=ordered,
            legs=legs,
            total_duration_s=_parse_duration_seconds(route.get("duration")),
            total_distance_m=_to_float(route.get("distanceMeters")),
            route_geometry=self._parse_geometry(route.get("polyline")),
        )

    # ------------------------------------------------------------------
    # Request shaping helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _lat_lng(coord: Coord) -> dict[str, dict[str, float]]:
        return {"latLng": {"latitude": coord.latitude, "longitude": coord.longitude}}

    @classmethod
    def _matrix_waypoint(cls, coord: Coord) -> dict[str, Any]:
        """A ``RouteMatrixOrigin``/``Destination`` (wraps the waypoint)."""
        return {"waypoint": {"location": cls._lat_lng(coord)}}

    @classmethod
    def _route_waypoint(cls, coord: Coord) -> dict[str, Any]:
        """A ``computeRoutes`` ``Waypoint`` (location only)."""
        return {"location": cls._lat_lng(coord)}

    def _routes_headers(self, field_mask: str) -> dict[str, str]:
        return {
            "X-Goog-Api-Key": self._api_key,
            "X-Goog-FieldMask": field_mask,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _parse_geometry(polyline: Any) -> Optional[RouteGeometry]:
        """Build a GeoJSON ``LineString`` from a ``GEO_JSON_LINESTRING`` polyline."""
        if not isinstance(polyline, dict):
            return None
        geo = polyline.get("geoJsonLinestring")
        if not isinstance(geo, dict):
            return None
        coordinates: list[list[float]] = []
        for point in geo.get("coordinates") or []:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                coordinates.append([float(point[0]), float(point[1])])
        return RouteGeometry(coordinates=coordinates)

    # ------------------------------------------------------------------
    # HTTP transport (single mockable seam)
    # ------------------------------------------------------------------
    async def _fetch_json(
        self,
        method: str,
        url: str,
        *,
        operation: str,
        params: Optional[dict[str, Any]] = None,
        json_body: Optional[dict[str, Any]] = None,
        headers: Optional[dict[str, str]] = None,
        timeout_ms: Optional[int] = None,
    ) -> Any:
        """Perform one HTTP call, translating any failure to RoutingUnavailable.

        This is the single point that touches the network — tests mock it (or the
        underlying :class:`aiohttp.ClientSession`).
        """
        if not self._api_key:
            raise RoutingUnavailable(
                f"Google {operation} unavailable: no Maps API key configured "
                f"(set {self.API_KEY_ENV} or pass api_key=...)",
                operation=operation,
            )
        effective_ms = timeout_ms or self._timeout_ms
        timeout = aiohttp.ClientTimeout(total=effective_ms / 1000)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.request(
                    method,
                    url,
                    params=params,
                    json=json_body,
                    headers=headers,
                ) as response:
                    if 200 <= response.status < 300:
                        return await response.json()
                    error_text = await response.text()
                    raise RoutingUnavailable(
                        f"Google {operation} HTTP {response.status}: "
                        f"{error_text[:300]}",
                        operation=operation,
                        status_code=response.status,
                    )
        except RoutingUnavailable:
            raise
        except asyncio.TimeoutError as exc:
            logger.warning("Google %s timed out after %d ms", operation, effective_ms)
            raise RoutingUnavailable(
                f"Google {operation} timed out after {effective_ms} ms",
                operation=operation,
            ) from exc
        except aiohttp.ClientError as exc:
            logger.warning("Google %s transport error: %s", operation, exc)
            raise RoutingUnavailable(
                f"Google {operation} transport error: {exc}",
                operation=operation,
            ) from exc
