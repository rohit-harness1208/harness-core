"""Routes for the IO Alerts / Insight Summary screens.

Separate router from alerts.py on purpose: that one is a live pull from the
client's alert source returning NormalizedAlert, while these read the `alerts`
table populated by the DDS + iConnect pipeline. Same payload path would break
the existing contract.

Copied from ``alerts.routes.io_alerts``. Same paths, methods, status codes and
bodies. Changes: the current user comes from ``get_current_user`` (behind the
``protected`` group) instead of ``get_required_user``; the work goes through
``FieldInsights`` (``get_field_insights``); the tenant is the
deployment's data tenant (``tenant_key()``), never the user's own.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from libs.data_models.alerts.io_alert_models import (
    IOAlertListResponse,
    IOInsightSummaryListResponse,
)
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_field_insights
from control_plane.api.routes.field_insights._shared import _resolve_provider_user_id
from control_plane.auth import User
from control_plane.auth.dependencies import get_current_user
from control_plane.features.field_insights import FieldInsights
from control_plane.features.field_insights.services.io_alerts import (
    CATEGORY_ALERT,
    CATEGORY_INSIGHT,
)
from control_plane.tenancy import tenant_key

logger = get_logger(__name__)

io_alerts_router = APIRouter(prefix="/io", tags=["io-alerts"])


@io_alerts_router.get("/alerts", response_model=IOAlertListResponse)
async def list_io_alerts(
    direction: str = Query(
        "received",
        description=(
            "'received' | 'generated'. NOTE: 'generated' has no data source "
            "identified yet and returns an empty list."
        ),
    ),
    status: Optional[str] = Query(
        None, description="Active | Completed | Dismissed | Expired"
    ),
    include_expired: bool = Query(
        False,
        description=(
            "Include alerts whose expiry_date has passed. Default false. "
            "Keyed on expiry_date, not on the status field -- the two "
            "disagree in the source data."
        ),
    ),
    sort: str = Query("expiry_date", description="expiry_date | created_at | title"),
    order: str = Query("desc", description="asc | desc"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    provider_user_id: Optional[str] = Query(
        None, description="Field user provider ID (admin override)"
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
) -> IOAlertListResponse:
    """IO Alerts for the authenticated rep.

    Backs the 'Alerts Received' and 'Alerts Generated' tabs. Non-admin users
    see their own; admins may pass provider_user_id, same convention as the
    HCP directory.
    """
    try:
        email = _resolve_provider_user_id(user, provider_user_id)
        if direction == "generated":
            # Deliberately an empty, well-formed page rather than a 404 or an
            # error: the tab exists in the UI and the FE should be able to
            # build against it before a source is identified.
            return IOAlertListResponse(
                total=0, returned=0, limit=limit, offset=offset, items=[]
            )
        return await field_insights.list_io_alerts(
            email,
            status=status,
            sort=sort,
            order=order,
            limit=limit,
            offset=offset,
            category=CATEGORY_ALERT,
            tenant=tenant_key(),
            include_expired=include_expired,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error listing IO alerts: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Error listing IO alerts")


@io_alerts_router.get("/insight-summaries", response_model=IOInsightSummaryListResponse)
async def list_io_insight_summaries(
    sort: str = Query("updated_at", description="updated_at | summary_count | name"),
    order: str = Query("desc", description="asc | desc"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    provider_user_id: Optional[str] = Query(
        None, description="Field user provider ID (admin override)"
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
) -> IOInsightSummaryListResponse:
    """IO Insight Summaries for the authenticated rep, grouped by HCP/account.

    limit/offset page over ENTITIES, not individual summaries -- each entity
    carries its full summary list, which is what the expandable row renders.
    """
    try:
        email = _resolve_provider_user_id(user, provider_user_id)
        return await field_insights.list_insight_summaries(
            email,
            sort=sort,
            order=order,
            limit=limit,
            offset=offset,
            tenant=tenant_key(),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error listing IO insight summaries: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500, detail="Error listing IO insight summaries"
        )


__all__ = ["io_alerts_router", "CATEGORY_ALERT", "CATEGORY_INSIGHT"]
