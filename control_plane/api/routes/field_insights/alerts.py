"""``/alerts``: live alerts from the client's alert source, for one rep.

Copied from ``alerts.routes.alerts``. Same path, method, status codes and body.
Mounted only for clients that opt in and whose alert-source provider loads
(``api/client_routers.py``), as the old client router was. Changes: the current
user comes from ``get_current_user`` (behind the ``protected`` group) instead
of ``get_required_user``; the work goes through ``FieldInsights``
(``get_field_insights``), and a refusal it raises (``RequestRejected``) becomes
the same ``HTTPException`` (``as_http``).
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from libs.data_models.alerts.alert_models import AlertListResponse
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_field_insights
from control_plane.api.routes.field_insights._shared import (
    _resolve_provider_user_id,
    as_http,
)
from control_plane.auth import User
from control_plane.auth.dependencies import get_current_user
from control_plane.features.field_insights import FieldInsights

logger = get_logger(__name__)

alerts_router = APIRouter(prefix="/alerts", tags=["alerts"])


@alerts_router.get("/", response_model=AlertListResponse)
async def list_alerts(
    status: str = Query(None, description="pending | approved | declined | synced"),
    brand: str = Query(None),
    alert_type: str = Query(None),
    provider_user_id: Optional[str] = Query(
        None, description="Field user provider ID (admin override)"
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
) -> AlertListResponse:
    """List alerts for the authenticated rep, with optional filters.

    Every call is a live read from the tenant's alert source (no local
    storage) — `status` is the load-bearing filter (Harness needs pending vs.
    history); `brand`/`alert_type` exist because the wireframe already
    groups by them. Non-admin users see their own alerts; admin users can
    pass provider_user_id to view another field user's alerts (same
    convention as the HCP directory). Read-only: alerts can no longer be
    approved or declined from Harness.
    """
    try:
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)
        with as_http():
            alerts = await field_insights.list_alerts(
                user,
                status=status,
                brand=brand,
                alert_type=alert_type,
                provider_user_id=effective_provider_id,
            )
        return AlertListResponse(alerts=alerts)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error listing alerts: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Error listing alerts")
