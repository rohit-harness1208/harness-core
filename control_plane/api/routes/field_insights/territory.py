"""Smart Routing REST endpoints — FE-driven direct map interactions.

Mounted at ``/api/v2/territory``. These are the thin endpoints the frontend
calls for actions that are *not* chat turns (screen mount, pin tap, the
"Plan my day" button). They return the **same card objects** the agent-tool
stream path emits (:mod:`smart_routing.models`), wrapped in the standard
``{code, success, message}`` envelope.

Tenant-agnostic by construction:

* the **rep** is resolved from the session — ``user.provider_user_id`` (the
  rep's email); there is no rep id in the request;
* the **tenant** is read from ``TENANT_NAME`` (one tenant per process) and
  dispatched through :func:`get_smart_routing_provider`;
* the service is built per request as
  ``SmartRoutingService(provider, GoogleRoutingService())``.

Authorization: the service raises :class:`NotInTerritory` (a
``PermissionError``) for any entity / ``pin_id`` outside the rep's current
alignment — mapped here to ``403``. Bad input (out-of-range coords, non-positive
radius, missing required fields) is rejected by the request models as ``422``.

The detail endpoints live under ``/territory/hcp`` and ``/territory/site``
(rather than ``/api/v2/hcp/...``) so they do not collide with the live
``hcp_v2`` directory routes, which own ``/api/v2/hcp/{id}`` and
``/api/v2/hcp/site/{id}``.

Copied from ``smart_routing.routes.territory``. Same paths, methods, status
codes and bodies. Mounted only for clients that opt in and whose smart-routing
provider loads (``api/client_routers.py``), as the old client router was.
Changes: the current user comes from ``get_current_user`` (behind the
``protected`` group) instead of ``get_required_user``; the per-request service
is built by ``FieldInsights.smart_routing_service`` (the same provider lookup
and Google seam, same sanitized 500s) for ``deployment.tenant_name``
(``TENANT_NAME``); ``StandardResponse`` is the api copy; the request body lives
in ``api/schemas/field_insights.py``. ``MapCard`` is field insights' copy of
the ``smart_routing.models`` type.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from libs.commons.device_location import device_location
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_field_insights
from control_plane.api.middleware.response_transformer import StandardResponse
from control_plane.api.routes.field_insights._shared import _resolve_provider_user_id
from control_plane.api.schemas.field_insights import PlanDayRequest
from control_plane.auth import User
from control_plane.auth.dependencies import get_current_user
from control_plane.config import get_settings
from control_plane.features.field_insights import FieldInsights
from control_plane.features.field_insights.domain.smart_routing import MapCard
from control_plane.features.field_insights.services.smart_routing.smart_routing_service import (  # noqa: E501
    SmartRoutingService,
)

logger = get_logger(__name__)

territory_router = APIRouter(prefix="/v2/territory", tags=["smart-routing"])

# Validation bounds shared by the query params and the plan-day body.
_LAT = dict(ge=-90.0, le=90.0)
_LNG = dict(ge=-180.0, le=180.0)


def get_smart_routing_service(
    field_insights: FieldInsights = Depends(get_field_insights),
) -> SmartRoutingService:
    """Build the per-request service: ``SmartRoutingService(provider, routing)``.

    The tenant is resolved from ``TENANT_NAME`` (single-tenant-per-process) and
    dispatched through the registry; the Google seam is constructed fresh (it
    reads its key from the environment). Exposed as a FastAPI dependency so
    tests can override it.

    This runs during dependency resolution — *before* the route body — so it
    must not let raw exceptions escape: the registry can raise
    ``LookupError``/``ValueError``/``TypeError`` (unknown / misconfigured tenant)
    and ``GoogleRoutingService()`` raises ``ValueError`` when its API key is
    missing. Both are converted to a sanitized ``500`` so the underlying message
    is never leaked to the client (it is logged server-side instead).
    """
    tenant_id = (get_settings().deployment.tenant_name or "").strip()
    if not tenant_id:
        raise HTTPException(status_code=500, detail="TENANT_NAME is not configured")
    try:
        # The provider lookup and GoogleRoutingService(); the service's own
        # constructor only stores them, so nothing new can fail in here.
        return field_insights.smart_routing_service(tenant_id)
    except HTTPException:
        raise
    except Exception:
        logger.exception("smart-routing service unavailable for tenant=%s", tenant_id)
        raise HTTPException(status_code=500, detail="Smart routing is not available")


def _resolve_rep(user: User, provider_user_id_override: Optional[str]) -> str:
    """Resolve the *acting rep's* ``provider_user_id`` for territory scoping.

    Mirrors the HCP-directory convention (:func:`_resolve_provider_user_id`):
    a territory belongs to a **field rep**, so an admin (or anyone testing on a
    rep's behalf) passes ``?provider_user_id=<rep>`` to act as that rep; a
    non-admin may only pass their own id (else ``403``). With no override the
    caller's own id is used — the normal field-rep case where the cookie
    identity *is* the rep.

    This keeps REST rep-resolution identical to the agent tools, which scope by
    the session's ``tamUserId`` (also a ``provider_user_id``). Without it a
    system-admin cookie — which is **not** a rep — resolves to an empty
    territory and every pin-detail tap returns a misleading ``403``.

    A resolved id that is still empty (no ``provider_user_id`` and no override)
    has no alignment and cannot be scoped — treated as ``403``.
    """
    rep = _resolve_provider_user_id(user, provider_user_id_override)
    if not rep:
        raise HTTPException(
            status_code=403,
            detail="No territory alignment for the current user",
        )
    return rep


def _resolve_origin(
    header_coords: tuple[Optional[float], Optional[float]],
    fallback_lat: Optional[float],
    fallback_lng: Optional[float],
) -> tuple[float, float]:
    """Resolve the request origin: device headers first, fallback second.

    The frontend sends the device location as ``X-Device-Latitude`` /
    ``X-Device-Longitude`` headers (parsed into ``header_coords``). If both are
    present they win; otherwise the deprecated query/body ``lat/lng`` fallback is
    used (so the FE can migrate without a lockstep deploy). With no usable origin
    from either source the request is rejected as ``422`` — the only 422 the
    location contract raises (the headers themselves are always optional).
    """
    header_lat, header_lng = header_coords
    if header_lat is not None and header_lng is not None:
        return header_lat, header_lng
    if fallback_lat is not None and fallback_lng is not None:
        return fallback_lat, fallback_lng
    raise HTTPException(
        status_code=422,
        detail=(
            "Origin required: send X-Device-Latitude and X-Device-Longitude "
            "headers (device location)."
        ),
    )


def _envelope(card: MapCard) -> dict[str, Any]:
    """Wrap a card model in the standard ``{code, success, message}`` envelope.

    Serializes with ``mode="json"`` so dates/enums become JSON-native; the
    response middleware leaves an already-enveloped dict untouched.
    """
    return StandardResponse.success(data=card.model_dump(mode="json"))


# Recognized filter tokens — the HTTP contract (kept in sync with
# clienta/smart_routing/mapping.py). An unrecognized value is a 422, never silently
# ignored (which would return the full in-radius set as if it were filtered).
# The ``type:`` values are enumerated (not prefix-matched) so ``type:foo`` is
# rejected rather than silently yielding an empty map.
_FILTER_TOKENS = frozenset({"dep", "call_plan", "type:site", "type:hcp"})


def _validate_filter(filter: Optional[str]) -> None:
    """Reject an unrecognized ``filter`` with 422."""
    if not filter:
        return
    if filter.strip().lower() in _FILTER_TOKENS:
        return
    raise HTTPException(
        status_code=422,
        detail=(
            f"Unrecognized filter '{filter}'. Allowed: dep, call_plan, type:site|hcp."
        ),
    )


@territory_router.get("")
async def get_territory(
    lat: Optional[float] = Query(
        None,
        description="DEPRECATED: use X-Device-Latitude header. Origin latitude.",
        **_LAT,
    ),
    lng: Optional[float] = Query(
        None,
        description="DEPRECATED: use X-Device-Longitude header. Origin longitude.",
        **_LNG,
    ),
    radius_miles: Optional[float] = Query(
        None, gt=0, description="Search radius in miles (default: tenant config)"
    ),
    filter: Optional[str] = Query(
        None,
        description="Optional filter: dep | call_plan | type:site | type:hcp",
    ),
    cluster: bool = Query(
        False, description="Server-cluster dense territories into cluster pins"
    ),
    provider_user_id: Optional[str] = Query(
        None, description="Field rep provider ID to act as (admin override)"
    ),
    device_coords: tuple[Optional[float], Optional[float]] = Depends(device_location),
    user: User = Depends(get_current_user),
    service: SmartRoutingService = Depends(get_smart_routing_service),
):
    """Load the rep's aligned, in-radius territory as a ``territory_map`` card.

    The origin is taken from the ``X-Device-Latitude`` / ``X-Device-Longitude``
    headers, falling back to the deprecated ``lat`` / ``lng`` query params; with
    neither the request is rejected as ``422``.
    """
    rep = _resolve_rep(user, provider_user_id)
    _validate_filter(filter)
    lat, lng = _resolve_origin(device_coords, lat, lng)
    try:
        card = await service.load_territory(
            rep, lat, lng, radius_miles, filter, cluster
        )
    except PermissionError as exc:  # NotInTerritory and bare PermissionError
        raise HTTPException(status_code=403, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        logger.exception("smart-routing load_territory failed (rep=%s)", rep)
        raise HTTPException(status_code=500, detail="Failed to load territory")
    return _envelope(card)


@territory_router.get("/hcp/{provider_id}")
async def get_hcp_detail(
    provider_id: str,
    provider_user_id: Optional[str] = Query(
        None, description="Field rep provider ID to act as (admin override)"
    ),
    user: User = Depends(get_current_user),
    service: SmartRoutingService = Depends(get_smart_routing_service),
):
    """Return the ``hcp_detail`` card for a tapped HCP pin (``403`` if the HCP is
    outside the rep's alignment)."""
    rep = _resolve_rep(user, provider_user_id)
    try:
        card = await service.hcp_detail(rep, provider_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        logger.exception(
            "smart-routing hcp_detail failed (rep=%s, provider_id=%s)",
            rep,
            provider_id,
        )
        raise HTTPException(status_code=500, detail="Failed to load HCP detail")
    return _envelope(card)


@territory_router.get("/site/{provider_id}")
async def get_site_detail(
    provider_id: str,
    provider_user_id: Optional[str] = Query(
        None, description="Field rep provider ID to act as (admin override)"
    ),
    user: User = Depends(get_current_user),
    service: SmartRoutingService = Depends(get_smart_routing_service),
):
    """Return the ``site_detail`` card for a tapped site pin (``403`` if the site
    is outside the rep's alignment)."""
    rep = _resolve_rep(user, provider_user_id)
    try:
        card = await service.site_detail(rep, provider_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        logger.exception(
            "smart-routing site_detail failed (rep=%s, provider_id=%s)",
            rep,
            provider_id,
        )
        raise HTTPException(status_code=500, detail="Failed to load site detail")
    return _envelope(card)


@territory_router.post("/plan-day")
async def plan_day(
    body: PlanDayRequest,
    provider_user_id: Optional[str] = Query(
        None, description="Field rep provider ID to act as (admin override)"
    ),
    device_coords: tuple[Optional[float], Optional[float]] = Depends(device_location),
    user: User = Depends(get_current_user),
    service: SmartRoutingService = Depends(get_smart_routing_service),
):
    """Build the optimized "Plan my day" route as an ``itinerary`` card (``403``
    if any supplied ``pin_id`` is outside the rep's alignment).

    The origin is taken from the ``X-Device-Latitude`` / ``X-Device-Longitude``
    headers, falling back to the deprecated body ``latitude`` / ``longitude``;
    with neither the request is rejected as ``422``.
    """
    rep = _resolve_rep(user, provider_user_id)
    _validate_filter(body.filter)
    lat, lng = _resolve_origin(device_coords, body.latitude, body.longitude)
    try:
        card = await service.plan_day(
            rep,
            lat,
            lng,
            body.radius_miles,
            body.max_stops,
            body.filter,
            body.pin_ids,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except HTTPException:
        raise
    except Exception:
        logger.exception("smart-routing plan_day failed (rep=%s)", rep)
        raise HTTPException(status_code=500, detail="Failed to plan day")
    return _envelope(card)
