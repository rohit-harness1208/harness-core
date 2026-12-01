"""Request bodies for the field insights routes.

Copied from the route modules they were defined in
(``target_lists.routes.target_lists``, ``smart_routing.routes.territory``).
Unchanged.
"""

from typing import Any, Optional

from pydantic import BaseModel, Field


class SaveTargetListBody(BaseModel):
    """Body for saving a previewed list via an explicit UI action (not the LLM).

    ``snapshot`` is the previewed ``target_list_card`` payload (columns, rows,
    count, total_matched, truncated). ``filter_spec`` is the spec that produced
    it — stored as provenance (and the re-run source once threaded onto the
    step). ``count`` is a convenience; when absent it's derived from the rows.
    """

    name: str = Field(..., min_length=1)
    snapshot: dict[str, Any]
    filter_spec: Optional[dict[str, Any]] = None
    count: Optional[int] = None
    tam_user_id: Optional[str] = None


class PlanDayRequest(BaseModel):
    """Body for ``POST /api/v2/territory/plan-day``.

    Either ``filter`` narrows the in-radius candidates or an explicit
    ``pin_ids`` list pins the stops; both are optional (the provider decides the
    default candidate set). Out-of-range coords / non-positive radius / a
    non-positive ``max_stops`` are rejected as ``422``.

    ``latitude`` / ``longitude`` are **deprecated**: the origin is now taken from
    the ``X-Device-Latitude`` / ``X-Device-Longitude`` request headers. They
    remain here as an optional fallback so the frontend can migrate without a
    lockstep deploy; when both headers are absent and these are omitted the
    endpoint rejects the request as ``422``.
    """

    latitude: Optional[float] = Field(
        None, ge=-90.0, le=90.0, description="DEPRECATED: use X-Device-Latitude header"
    )
    longitude: Optional[float] = Field(
        None,
        ge=-180.0,
        le=180.0,
        description="DEPRECATED: use X-Device-Longitude header",
    )
    radius_miles: Optional[float] = Field(None, gt=0)
    max_stops: int = Field(..., ge=1)
    filter: Optional[str] = None
    pin_ids: Optional[list[str]] = None


__all__ = ["PlanDayRequest", "SaveTargetListBody"]
