"""SmartRoutingService — the tenant-agnostic Territory Map orchestrator.

This is the "brain" that assembles the cross-cutting ``map_card`` payloads
(:mod:`smart_routing.models`). It composes two collaborators and owns **no** DB
or Google specifics itself:

* a :class:`~control_plane.features.field_insights.extension_points.SmartRoutingSource` — the
  tenant data layer (aligned territory entities, detail cards, plan candidates,
  per-entity score factors / reasons, unmapped items, routing config);
* a :class:`~smart_routing.services.google_routing_service.GoogleRoutingService`
  — the single Google seam (used only by :meth:`plan_day`; a plain territory
  load never calls Google so it stays fast and free).

Responsibilities:

* **load_territory** — enrich each provider entity into a :class:`Pin` (composite
  score = weighted ``score_factors`` + straight-line proximity, plus the
  provider's ``score_reasons``, nav/detail deep-links) and optionally
  server-cluster dense territories. No header counts — the FE derives any display
  totals from the pins. Unmapped (no-coordinate) entities are a *separate*
  coverage population surfaced alongside via ``unmapped_items``.
* **hcp_detail / site_detail** — delegate to the provider; a ``None`` result
  means the id is outside the rep's alignment → raise :class:`NotInTerritory`
  (the route layer maps it to ``403``).
* **plan_day** — optimize an **open-ended** day route (ends at the last stop, no
  return to origin) via one ``computeRoutes`` call; on
  :class:`RoutingUnavailable` degrade to a straight-line nearest-neighbour route
  with ``routing_degraded=true``.

All public methods return Agent A's frozen Pydantic models; :func:`to_map_card`
wraps one into the discriminated ``map_card`` union (optionally attaching a
:class:`MapDirective` for the agent tools).

Copied from ``smart_routing/services/smart_routing_service.py``. Changes: imports point at this feature's copies.
The card models are field insights' copy (``domain/smart_routing.py``).
"""

from __future__ import annotations

from datetime import date
from typing import Callable, Optional

from libs.logging.logging import get_logger

from control_plane.features.field_insights.domain.smart_routing import (
    HcpDetail,
    HcpPin,
    HcpPreview,
    Itinerary,
    ItineraryStop,
    ItineraryTotals,
    MapCard,
    MapCenter,
    MapDirective,
    Pin,
    RouteGeometry,
    SiteDetail,
    SitePin,
    SitePreview,
    TerritoryEntity,
    TerritoryMap,
)
from control_plane.features.field_insights.extension_points import SmartRoutingSource
from control_plane.features.field_insights.services.smart_routing import (
    clustering,
    geo,
    scoring,
)
from control_plane.features.field_insights.services.smart_routing.google_routing_service import (
    GoogleRoutingService,
)
from control_plane.features.field_insights.services.smart_routing.routing_types import (
    Coord,
    RoutingUnavailable,
    Stop,
)

logger = get_logger(__name__)

# Defaults applied when the tenant config omits a key.
_DEFAULT_RADIUS_MILES = 15.0
_DEFAULT_CLUSTER_THRESHOLD = 50
_DEFAULT_CLUSTER_PRECISION = 2
_DEFAULT_CLUSTER_MIN_SIZE = 2
_DEFAULT_AVG_SPEED_MPH = 30.0
# Fallback when the routing service does not expose its own waypoint cap
# (e.g. a test double). The real GoogleRoutingService.MAX_WAYPOINTS is 25.
_DEFAULT_MAX_WAYPOINTS = 25

_ORDERING_OPTIMIZED = "priority + drive"
_ORDERING_DEGRADED = "priority + distance (estimated)"


class NotInTerritory(PermissionError):
    """Raised when a requested entity is outside the rep's current alignment.

    Subclasses :class:`PermissionError` so the route layer can catch a single
    type for the ``403`` mapping (the provider also raises bare
    ``PermissionError`` for out-of-alignment plan ``pin_ids``)."""


def to_map_card(card: MapCard, directive: Optional[MapDirective] = None) -> MapCard:
    """Wrap a card model into the ``map_card`` union, optionally attaching a
    :class:`MapDirective`.

    Every card already carries its discriminating ``type``; this helper exists so
    the agent tools (Agent F) can graft on a map-movement ``directive``
    (``focus`` / ``draw_route`` / ``open_detail`` …) without mutating the frozen
    model. Returns ``card`` unchanged when no directive is supplied.
    """
    if directive is None:
        return card
    return card.model_copy(update={"directive": directive})


class SmartRoutingService:
    """Assembles ``map_card`` payloads from a provider + the Google routing seam."""

    def __init__(
        self,
        provider: SmartRoutingSource,
        routing: GoogleRoutingService,
        *,
        clock: Callable[[], date] = date.today,
    ) -> None:
        self._provider = provider
        self._routing = routing
        self._clock = clock

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------
    def _config(self) -> dict:
        return self._provider.get_routing_config() or {}

    def _resolve_radius(self, radius_miles: Optional[float]) -> float:
        if radius_miles is not None:
            return float(radius_miles)
        return float(self._config().get("default_radius_miles", _DEFAULT_RADIUS_MILES))

    # ------------------------------------------------------------------
    # Territory
    # ------------------------------------------------------------------
    async def load_territory(
        self,
        rep_user_id: str,
        lat: float,
        lng: float,
        radius_miles: Optional[float],
        filter: Optional[str] = None,
        cluster: bool = False,
        origin_label: Optional[str] = None,
    ) -> TerritoryMap:
        """Build the territory map card for the rep's aligned, in-radius entities.

        No Google call — proximity scoring is straight-line so the load is fast
        and free. Unmapped (no-coordinate) entities are fetched separately and
        reported as a coverage caveat via ``unmapped_items``.

        ``origin_label`` labels the map centre — the named place ("Foley, AL")
        when the rep asked around one; defaults to "Your Location" for the raw
        device origin.
        """
        cfg = self._config()
        radius = self._resolve_radius(radius_miles)
        weights = cfg.get("score_weights", {}) or {}

        entities = await self._provider.get_territory(
            rep_user_id, lat, lng, radius, filter
        )
        unmapped = await self._provider.get_unmapped_items(rep_user_id)

        individuals, cluster_pins, _clustered = self._partition(entities, cluster, cfg)

        pins: list[Pin] = [
            self._to_pin(entity, radius, weights) for entity in individuals
        ]
        pins.extend(cluster_pins)

        return TerritoryMap(
            map_center=MapCenter(
                latitude=lat, longitude=lng, label=origin_label or "Your Location"
            ),
            radius_miles=radius,
            unmapped_items=unmapped,
            pins=pins,
        )

    def _partition(
        self, entities: list[TerritoryEntity], cluster: bool, cfg: dict
    ) -> tuple[list[TerritoryEntity], list, int]:
        """Decide individual-vs-clustered: server-cluster only when the caller
        asked *and* the territory exceeds the configured threshold."""
        threshold = int(cfg.get("cluster_threshold", _DEFAULT_CLUSTER_THRESHOLD))
        if not cluster or len(entities) <= threshold:
            return list(entities), [], 0
        return clustering.cluster_entities(
            entities,
            precision=int(cfg.get("cluster_precision", _DEFAULT_CLUSTER_PRECISION)),
            min_size=int(cfg.get("cluster_min_size", _DEFAULT_CLUSTER_MIN_SIZE)),
        )

    def _to_pin(self, entity: TerritoryEntity, radius: float, weights: dict) -> Pin:
        """Enrich a provider entity into a scored, deep-linked territory pin."""
        factors = self._provider.score_factors(entity)
        proximity = scoring.proximity_factor(entity.straight_line_mi, radius)
        score = scoring.compute_score(factors, proximity, weights)
        reasons = self._provider.score_reasons(entity)
        distance = (
            round(entity.straight_line_mi, 1)
            if entity.straight_line_mi is not None
            else None
        )
        nav = geo.nav_url(entity.lat, entity.lng)

        if entity.pin_type == "site":
            return SitePin(
                pin_id=entity.pin_id,
                provider_id=entity.provider_id,
                latitude=entity.lat,
                longitude=entity.lng,
                label=entity.label,
                flags=entity.flags,
                distance_miles=distance,
                score=score,
                reasons=reasons,
                preview=SitePreview(
                    site_type=entity.label.secondary,
                    target_count=entity.target_count,
                ),
                nav_url=nav,
                detail_url=self._provider.detail_url("site", entity.provider_id),
            )
        return HcpPin(
            pin_id=entity.pin_id,
            provider_id=entity.provider_id,
            latitude=entity.lat,
            longitude=entity.lng,
            label=entity.label,
            flags=entity.flags,
            distance_miles=distance,
            score=score,
            reasons=reasons,
            preview=self._hcp_preview(entity),
            nav_url=nav,
            detail_url=self._provider.detail_url("hcp", entity.provider_id),
        )

    def _hcp_preview(self, entity: TerritoryEntity) -> HcpPreview:
        """Build the compact HCP territory preview from the lean entity.

        ``TerritoryEntity`` carries no dedicated preview fields, so only the
        unambiguous engagement signal is populated (see report-back open item).
        """
        last_visit = entity.last_visit_date
        days_since = (self._clock() - last_visit).days if last_visit else None
        return HcpPreview(
            last_interaction_date=last_visit,
            days_since_last_visit=days_since,
        )

    # ------------------------------------------------------------------
    # Detail
    # ------------------------------------------------------------------
    async def hcp_detail(self, rep_user_id: str, provider_id: str) -> HcpDetail:
        """Return the HCP detail card; raise :class:`NotInTerritory` (→ 403) when
        the HCP is outside the rep's alignment."""
        detail = await self._provider.get_hcp_detail(rep_user_id, provider_id)
        if detail is None:
            raise NotInTerritory(f"HCP {provider_id} is not in your territory")
        return detail

    async def site_detail(self, rep_user_id: str, provider_id: str) -> SiteDetail:
        """Return the site detail card; raise :class:`NotInTerritory` (→ 403) when
        the site is outside the rep's alignment."""
        detail = await self._provider.get_site_detail(rep_user_id, provider_id)
        if detail is None:
            raise NotInTerritory(f"Site {provider_id} is not in your territory")
        return detail

    # ------------------------------------------------------------------
    # Plan my day
    # ------------------------------------------------------------------
    async def plan_day(
        self,
        rep_user_id: str,
        lat: float,
        lng: float,
        radius_miles: Optional[float],
        max_stops: int,
        filter: Optional[str] = None,
        pin_ids: Optional[list[str]] = None,
    ) -> Itinerary:
        """Build an **open-ended** optimized day route (ends at the last stop).

        Candidates come from the provider (explicit ``pin_ids`` outside the rep's
        alignment raise ``PermissionError``, which propagates → 403). On
        :class:`RoutingUnavailable` the route degrades to a straight-line
        nearest-neighbour ordering with ``routing_degraded=true``.
        """
        cfg = self._config()
        radius = self._resolve_radius(radius_miles)

        # PermissionError (out-of-alignment pin_ids) intentionally propagates.
        candidates = await self._provider.get_plan_candidates(
            rep_user_id, lat, lng, radius, max_stops, filter, pin_ids
        )
        capped = self._cap_candidates(candidates, max_stops)
        if not capped:
            return self._empty_itinerary()

        origin = Coord(latitude=lat, longitude=lng)
        stops = [
            Stop(coord=Coord(latitude=e.lat, longitude=e.lng), ref=e.pin_id)
            for e in capped
        ]
        avg_speed = float(cfg.get("avg_speed_mph", _DEFAULT_AVG_SPEED_MPH))
        try:
            route = await self._routing.optimize_route(origin, stops)
            return self._optimized_itinerary(origin, capped, route, avg_speed)
        except RoutingUnavailable as exc:
            logger.warning(
                "routing unavailable for plan_day (rep=%s); degrading to "
                "straight-line nearest-neighbour: %s",
                rep_user_id,
                exc,
            )
            return self._degraded_itinerary(origin, capped, cfg)

    def _cap_candidates(
        self, candidates: list[TerritoryEntity], max_stops: int
    ) -> list[TerritoryEntity]:
        """Trim plan candidates to the effective stop limit.

        Bounded by both the caller's ``max_stops`` *and* the routing service's
        hard waypoint cap (``optimize_route`` raises ``ValueError`` above it), so
        an oversized ``max_stops`` / a long explicit ``pin_ids`` list can never
        crash plan-my-day. A non-positive ``max_stops`` means "no route" (zero
        stops) — NOT the full waypoint cap. Any drop is logged (no silent
        truncation)."""
        if max_stops <= 0:
            return []
        waypoint_cap = getattr(self._routing, "MAX_WAYPOINTS", _DEFAULT_MAX_WAYPOINTS)
        limit = min(max_stops, waypoint_cap)
        if len(candidates) > limit:
            logger.info(
                "plan_day capping %d candidates to %d stops "
                "(max_stops=%s, waypoint_cap=%d)",
                len(candidates),
                limit,
                max_stops,
                waypoint_cap,
            )
        return candidates[:limit]

    @staticmethod
    def _empty_itinerary() -> Itinerary:
        return Itinerary(
            totals=ItineraryTotals(stops=0, drive_miles=0.0, est_minutes=0),
            ordering=_ORDERING_OPTIMIZED,
            routing_degraded=False,
            stops=[],
            route_geometry=None,
            directions_url=None,
        )

    def _optimized_itinerary(
        self,
        origin: Coord,
        capped: list[TerritoryEntity],
        route,
        avg_speed: float,
    ) -> Itinerary:
        """Assemble the itinerary from an optimized round-trip route, dropping the
        return-to-origin leg so the day ends at the last stop.

        Google's ``legs`` align with the stops it actually routed, in order:
        ``legs[0..k-1]`` are the forward legs reaching the ``k`` optimized stops
        and ``legs[k]`` is the return-to-origin leg (dropped). Only those ``k``
        positions consume a Google leg; any stop Google *omitted* from its order
        (a malformed/partial response) is appended and gets a straight-line leg
        instead — so the return leg is never mis-applied to an appended stop.
        """
        google_order = self._google_order(route.ordered_stop_indices, len(capped))
        # Google returned a route but no usable optimized order — every leg would
        # be straight-line haversine, so this is NOT an optimized route. Degrade
        # honestly (nearest-neighbour, routing_degraded=True) rather than label an
        # all-straight-line result "priority + drive".
        if not google_order:
            return self._degraded_itinerary(origin, capped, self._config())
        visit_order = self._append_missing(google_order, len(capped))
        legs = route.legs
        n_google = len(google_order)

        stops: list[ItineraryStop] = []
        cumulative = 0.0
        total_minutes = 0.0
        prev_lat, prev_lng = origin.latitude, origin.longitude
        for position, idx in enumerate(visit_order):
            entity = capped[idx]
            leg = (
                legs[position] if position < n_google and position < len(legs) else None
            )
            if leg is not None:
                leg_mi = geo.meters_to_miles(leg.distance_m)
                total_minutes += leg.duration_s / 60.0
            else:
                leg_mi = geo.haversine_miles(prev_lat, prev_lng, entity.lat, entity.lng)
                total_minutes += (leg_mi / avg_speed * 60.0) if avg_speed > 0 else 0.0
            cumulative += leg_mi
            stops.append(self._stop(entity, position + 1, leg_mi, cumulative))
            prev_lat, prev_lng = entity.lat, entity.lng

        coords = [(capped[i].lat, capped[i].lng) for i in visit_order]
        return Itinerary(
            totals=ItineraryTotals(
                stops=len(stops),
                drive_miles=round(cumulative, 1),
                est_minutes=round(total_minutes),
            ),
            ordering=_ORDERING_OPTIMIZED,
            routing_degraded=False,
            stops=stops,
            route_geometry=self._open_route_geometry(origin, legs, n_google, coords),
            directions_url=geo.directions_url(origin, coords),
        )

    @staticmethod
    def _open_route_geometry(
        origin: Coord,
        legs: list,
        n_google: int,
        coords: list[tuple[float, float]],
    ) -> RouteGeometry:
        """Road-following geometry for the *open-ended* route.

        Google routes a round trip to optimize the order, so its full-route
        polyline includes the return-to-origin leg the itinerary drops. Assemble
        the drawn path from the **forward** legs only (``legs[:n_google]``),
        stitching each leg's polyline (dropping the shared join vertex). Falls
        back to straight segments through the stops when leg polylines are absent
        or some stops were appended without a Google leg — never draws the return
        leg.
        """
        forward = legs[:n_google]
        if (
            forward
            and len(forward) == len(coords)
            and all(leg.geometry and leg.geometry.coordinates for leg in forward)
        ):
            merged: list[list[float]] = []
            for i, leg in enumerate(forward):
                pts = leg.geometry.coordinates
                merged.extend(pts if i == 0 else pts[1:])
            return RouteGeometry(coordinates=merged)
        return geo.line_string(origin, coords)

    def _degraded_itinerary(
        self, origin: Coord, capped: list[TerritoryEntity], cfg: dict
    ) -> Itinerary:
        """Straight-line nearest-neighbour fallback when Google is unavailable."""
        avg_speed = float(cfg.get("avg_speed_mph", _DEFAULT_AVG_SPEED_MPH))
        ordered_entities, leg_miles = self._nearest_neighbour(origin, capped)

        stops: list[ItineraryStop] = []
        cumulative = 0.0
        for position, (entity, leg_mi) in enumerate(zip(ordered_entities, leg_miles)):
            cumulative += leg_mi
            stops.append(self._stop(entity, position + 1, leg_mi, cumulative))

        est_minutes = round(cumulative / avg_speed * 60) if avg_speed > 0 else None
        coords = [(e.lat, e.lng) for e in ordered_entities]
        return Itinerary(
            totals=ItineraryTotals(
                stops=len(stops),
                drive_miles=round(cumulative, 1),
                est_minutes=est_minutes,
            ),
            ordering=_ORDERING_DEGRADED,
            routing_degraded=True,
            stops=stops,
            route_geometry=geo.line_string(origin, coords),
            directions_url=geo.directions_url(origin, coords),
        )

    @staticmethod
    def _nearest_neighbour(
        origin: Coord, capped: list[TerritoryEntity]
    ) -> tuple[list[TerritoryEntity], list[float]]:
        """Greedy nearest-neighbour visit order on straight-line distance."""
        remaining = list(capped)
        ordered: list[TerritoryEntity] = []
        leg_miles: list[float] = []
        cur_lat, cur_lng = origin.latitude, origin.longitude
        while remaining:
            best = min(
                range(len(remaining)),
                key=lambda i: geo.haversine_miles(
                    cur_lat, cur_lng, remaining[i].lat, remaining[i].lng
                ),
            )
            entity = remaining.pop(best)
            leg_miles.append(
                geo.haversine_miles(cur_lat, cur_lng, entity.lat, entity.lng)
            )
            ordered.append(entity)
            cur_lat, cur_lng = entity.lat, entity.lng
        return ordered, leg_miles

    @staticmethod
    def _google_order(ordered_indices: list[int], count: int) -> list[int]:
        """Sanitize Google's optimized index list: keep in-range, de-duplicated
        indices in Google's order. These are the only positions whose drive
        ``legs`` are trustworthy."""
        seen: set[int] = set()
        order: list[int] = []
        for i in ordered_indices or []:
            if 0 <= i < count and i not in seen:
                seen.add(i)
                order.append(i)
        return order

    @staticmethod
    def _append_missing(order: list[int], count: int) -> list[int]:
        """Append any candidate index Google omitted from its order, so every
        stop is still visited (their legs are filled in straight-line)."""
        seen = set(order)
        full = list(order)
        for i in range(count):
            if i not in seen:
                full.append(i)
        return full

    def _stop(
        self,
        entity: TerritoryEntity,
        order: int,
        leg_mi: Optional[float],
        cumulative: float,
    ) -> ItineraryStop:
        return ItineraryStop(
            order=order,
            pin_id=entity.pin_id,
            pin_type=entity.pin_type,
            provider_id=entity.provider_id,
            name=entity.label.primary,
            secondary=entity.label.secondary,
            affiliated_account=entity.affiliated_account,
            leg_miles=round(leg_mi, 1) if leg_mi is not None else None,
            cumulative_miles=round(cumulative, 1),
            reasons=self._provider.score_reasons(entity),
            latitude=entity.lat,
            longitude=entity.lng,
        )
