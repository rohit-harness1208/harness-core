"""``/dashboard``, ``/analytics/metrics`` and ``/analytics/scorecard``: the HQ
dashboards, user-activity metrics and the activity leaderboard.

Copied from ``analytics.routes.dashboard``, ``analytics.routes.metrics`` and
``analytics.routes.scorecard`` (one module: their handler names do not clash).
Same paths, methods, status codes and bodies. Changes:

- each ``PermissionManager`` decorator is the same ``require_scope(...)``
  check, awaited first thing in the handler (as with the decorator, request
  validation runs first: an invalid request is 422 even for a refused user);
- the caller is ``CurrentUser`` (behind the ``protected`` group); the old
  handlers called ``get_required_user(request)`` in their body, after the
  checks above, and the app had already authenticated the request, so it is
  the same user;
- the work goes through ``Analytics`` (``get_analytics``); the scorecard's
  admin override uses the field insights helper (``FieldInsights
  .resolve_provider_user_id``, the same 403).

The client analytics/compliance routers (some on the same paths) stay in the
client packs and mount after these, as before: ``/analytics/metrics/v2`` is
still answered here (pinned by a test).
"""

from datetime import date
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from libs.database.user_repository import get_auth_broker_sub_by_provider_user_id

from control_plane.api.dependencies import get_analytics
from control_plane.api.routes.field_insights._shared import _resolve_provider_user_id
from control_plane.auth.dependencies import (
    CurrentTenant,
    CurrentUser,
    OptionalUser,
    get_access_service,
    require_scope,
)
from control_plane.auth.services.access import AccessService
from control_plane.features.analytics import EMPTY_PERSONAL_METADATA, Analytics

AnalyticsDep = Annotated[Analytics, Depends(get_analytics)]
AccessDep = Annotated[AccessService, Depends(get_access_service)]

# The old decorators: PermissionManager(scope, scope_store, error_message).
_VIEW_DASHBOARD = require_scope(
    "view_dashboard", "ANALYTICS", "You dont have permission to view dashboard."
)
_VIEW_METRICS = require_scope(
    "view_user_activity",
    "METRICS",
    "You don't have permission to view user activity metrics.",
)
_VIEW_LEADERBOARD = require_scope(
    "view_user_activity",
    "METRICS",
    "You don't have permission to view the activity leaderboard.",
)
_VIEW_ME = require_scope(
    "view_user_activity",
    "METRICS",
    "You don't have permission to view your activity metadata.",
)


# ---------- /dashboard (analytics.routes.dashboard) ----------

dashboard_router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@dashboard_router.get("")
async def get_dashboard(
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
    type: str = Query(
        "usage_analytics",
        description="Dashboard type (currently only 'usage_analytics')",
    ),
):
    """
    Get analytics dashboard data from S3.

    Admin-only endpoint (Acme.com email or HQ_ROLE_ACCESS_LIST).

    Query Parameters:
    - date: Optional date in YYYY-MM-DD format. Defaults to today.
    - type: Dashboard type. Currently only 'usage_analytics' is supported.

    Returns:
    - Dashboard JSON data from S3
    """
    await _VIEW_DASHBOARD(scope_user, access)
    try:
        # # Check if user is admin
        # if not DashboardService.is_admin(user):
        #     raise HTTPException(
        #         status_code=403,
        #         detail="Access denied. This endpoint is only accessible to administrators.",
        #     )

        # Get dashboard from service
        dashboard_data = await analytics.dashboard_url(dashboard_type=type)

        return dashboard_data

    except KeyError:
        raise HTTPException(
            status_code=400,
            detail="Invalid dashboard type. Currently only 'usage_analytics' is supported.",
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error fetching dashboard: {str(e)}"
        )


# ---------- /analytics/metrics (analytics.routes.metrics) ----------

metrics_router = APIRouter(prefix="/analytics/metrics", tags=["analytics-metrics"])
SUPPORTED_PERSONAS = {"tam", "msl"}


def _normalize_persona(persona: str) -> str:
    raw_persona = (
        persona if isinstance(persona, str) else getattr(persona, "default", "tam")
    )
    normalized = (raw_persona or "tam").strip().lower()
    if normalized not in SUPPORTED_PERSONAS:
        raise HTTPException(
            status_code=400,
            detail=("persona must be one of: " + ", ".join(sorted(SUPPORTED_PERSONAS))),
        )
    return normalized


@metrics_router.get("/")
async def get_user_activity_metrics(
    user: CurrentUser,
    tenant: CurrentTenant,
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
    start_date: date = Query(
        ...,
        description="Start date (inclusive) in YYYY-MM-DD format.",
    ),
    end_date: date = Query(
        ...,
        description="End date (inclusive) in YYYY-MM-DD format.",
    ),
    persona: str = Query(
        "tam",
        description="Persona to scope metrics by. Supported values: tam, msl.",
    ),
):
    await _VIEW_METRICS(scope_user, access)
    if start_date > end_date:
        raise HTTPException(
            status_code=400,
            detail="start_date must be on or before end_date.",
        )

    normalized_persona = _normalize_persona(persona)
    return await analytics.user_activity_metrics(
        tenant.data_tenant,
        start_date=start_date,
        end_date=end_date,
        persona=normalized_persona,
    )


@metrics_router.get("/v2")
@metrics_router.get("/v2/")
async def get_user_activity_metrics_v2(
    user: CurrentUser,
    tenant: CurrentTenant,
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
    start_date: date = Query(
        ...,
        description="Start date (inclusive) in YYYY-MM-DD format.",
    ),
    end_date: date = Query(
        ...,
        description="End date (inclusive) in YYYY-MM-DD format.",
    ),
    persona: str = Query(
        "tam",
        description="Persona to scope metrics by. Supported values: tam, msl.",
    ),
):
    await _VIEW_METRICS(scope_user, access)
    if start_date > end_date:
        raise HTTPException(
            status_code=400,
            detail="start_date must be on or before end_date.",
        )

    normalized_persona = _normalize_persona(persona)
    metrics = await analytics.user_activity_metrics(
        tenant.data_tenant,
        start_date=start_date,
        end_date=end_date,
        persona=normalized_persona,
    )
    return analytics.metrics_dashboard(
        start_date,
        end_date,
        metrics,
        persona=normalized_persona,
    )


# ---------- /analytics/scorecard (analytics.routes.scorecard) ----------

scorecard_router = APIRouter(
    prefix="/analytics/scorecard", tags=["analytics-scorecard"]
)


@scorecard_router.get("/")
async def get_scorecard_leaderboard(
    user: CurrentUser,
    tenant: CurrentTenant,
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
    start_date: date = Query(
        ...,
        description="Start date (inclusive) in YYYY-MM-DD format.",
    ),
    end_date: date = Query(
        ...,
        description="End date (inclusive) in YYYY-MM-DD format.",
    ),
    limit: Optional[int] = Query(
        5,
        ge=1,
        description="Max number of leaderboard entries to return (default 5).",
    ),
    persona: Optional[str] = Query(
        None,
        description="Filter the cohort to a single persona code (e.g. 'MSL').",
    ),
    ta: Optional[str] = Query(
        None,
        description="Filter the cohort to a single therapeutic area (e.g. 'oncology').",
    ),
):
    """Return the ranked activity leaderboard for the caller's tenant (HQ only)."""
    await _VIEW_LEADERBOARD(scope_user, access)
    if start_date > end_date:
        raise HTTPException(
            status_code=400,
            detail="start_date must be on or before end_date.",
        )

    return await analytics.leaderboard(
        tenant.data_tenant,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
        persona=persona,
        ta=ta,
    )


@scorecard_router.get("/options")
async def get_scorecard_filter_options(
    user: CurrentUser,
    tenant: CurrentTenant,
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
):
    """Return the persona and therapeutic-area dropdown options for the caller's tenant."""
    await _VIEW_LEADERBOARD(scope_user, access)
    return await analytics.filter_options(tenant.data_tenant)


@scorecard_router.get("/me")
async def get_personal_scorecard(
    user: CurrentUser,
    tenant: CurrentTenant,
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
    provider_user_id: Optional[str] = Query(
        None,
        description=(
            "Field rep to scope this response to. HQ passes the selected rep's "
            "provider id. Omit to use the caller."
        ),
    ),
):
    """Return activity breakdown (today + past week) and streak.

    Defaults to the caller. An admin may pass ``provider_user_id`` to view a
    rep; anyone else requesting another rep gets 403. A rep with no login sub
    has no attributable activity and receives the empty payload. Internal
    (non-"user" role) accounts receive empty data when viewing themselves.
    """
    await _VIEW_ME(scope_user, access)
    target_sub = user.sub
    skip_role_gate = False
    requested = (provider_user_id or "").strip()
    own = (getattr(user, "provider_user_id", None) or "").strip()
    if requested and requested != own:
        resolved = _resolve_provider_user_id(user, requested)
        rep_sub = await get_auth_broker_sub_by_provider_user_id(resolved)
        if not rep_sub:
            return dict(EMPTY_PERSONAL_METADATA)
        target_sub = rep_sub
        skip_role_gate = True

    return await analytics.personal_metadata(
        tenant_name=tenant.data_tenant,
        user_auth_broker_sub=target_sub,
        user_role_name=user.role,
        skip_role_gate=skip_role_gate,
    )


__all__ = ["dashboard_router", "metrics_router", "scorecard_router"]
