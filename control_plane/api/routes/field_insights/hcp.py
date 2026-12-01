"""``/hcp``: HCP directory v1 (lists, specialties, interaction history, details).

Copied from ``hcp_directory.routes.hcp``. Same paths, methods, status codes and
bodies. Changes: the current user comes from ``get_current_user`` (behind the
``protected`` group) instead of ``get_required_user``; the work goes through
``FieldInsights`` (``get_field_insights``); ``StandardResponse`` is the api copy.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from libs.data_models.hcp.hcp_models import HCPDetailResponse, SiteDetailResponse
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_field_insights
from control_plane.api.middleware.response_transformer import StandardResponse
from control_plane.api.routes.field_insights._shared import _resolve_provider_user_id
from control_plane.auth import User
from control_plane.auth.dependencies import get_current_user
from control_plane.features.field_insights import (
    EntityType,
    FieldInsights,
    SortOrder,
    ViewScope,
)

hcp_router = APIRouter(prefix="/hcp", tags=["hcp"])
logger = get_logger(__name__)


@hcp_router.get("")
async def get_all_entities(
    entity_type: EntityType = Query(
        EntityType.HCP,
        description="Toggle between 'hcp' and 'site'",
    ),
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    limit: int = Query(20, ge=1, le=100, description="Records per page (max 100)"),
    search: str = Query(None, description="Search term"),
    specialty: str = Query(
        None,
        description="Filter HCPs by primary specialty (exact match, ignored for sites)",
    ),
    sort_by: str = Query(
        None, description="Field to sort by (defaults vary by entity_type)"
    ),
    sort_order: Optional[SortOrder] = Query(
        None, description="Sort direction (defaults: desc for hcp, asc for site)"
    ),
    provider_user_id: Optional[str] = Query(
        None, description="Field user provider ID (admin override)"
    ),
    view_scope: ViewScope = Query(
        ViewScope.REGION,
        description="Directory visibility scope: alignment, ecosystem, or all",
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """
    Get a paginated list of HCPs or sites in a selected field user's territory.

    Use entity_type=hcp (default) to list HCPs, or entity_type=site to list sites.
    Non-admin users see their own territory. Admin users can pass provider_user_id
    to view any field user's data.
    """
    try:
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)

        if entity_type == EntityType.SITE:
            effective_sort_order = (sort_order or SortOrder.ASC).value
            result = field_insights.list_sites(
                provider_user_id=effective_provider_id,
                page=page,
                limit=limit,
                search=search,
                sort_by=sort_by or "site_name",
                sort_order=effective_sort_order,
                view_scope=view_scope.value,
            )
        else:
            effective_sort_order = (sort_order or SortOrder.DESC).value
            result = field_insights.list_hcps(
                provider_user_id=effective_provider_id,
                page=page,
                limit=limit,
                search=search,
                specialty=specialty,
                sort_by=sort_by or "last_interaction_date",
                sort_order=effective_sort_order,
                view_scope=view_scope.value,
            )

        logger.info(
            f"Returning {len(result['data'])} {entity_type.value}s "
            f"(page {page}/{result['pages']}) for provider {effective_provider_id} "
            f"(requested by {user.provider_user_id})"
        )

        return StandardResponse.paginated(
            data=result["data"],
            total=result["total"],
            page=result["page"],
            limit=result["limit"],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching {entity_type.value} list: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to fetch {entity_type.value} list"
        )


@hcp_router.get("/specialties")
async def get_specialties(
    provider_user_id: Optional[str] = Query(
        None, description="Field user provider ID (admin override)"
    ),
    view_scope: ViewScope = Query(
        ViewScope.REGION,
        description="Directory visibility scope: alignment, ecosystem, or all",
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """Return the sorted list of unique HCP specialties for the selected field user."""
    try:
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)
        specialties = field_insights.hcp_specialties(
            effective_provider_id,
            view_scope=view_scope.value,
        )
        return StandardResponse.success(data=specialties)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching specialties: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch specialties")


@hcp_router.get("/interaction-history")
async def get_interaction_history(
    hcp_mdm_id: Optional[int] = Query(
        None, description="HCP MDM ID to filter interaction history"
    ),
    site_mdm_id: Optional[int] = Query(
        None, description="Site/HCO MDM ID to filter interaction history"
    ),
    provider_user_id: Optional[str] = Query(
        None, description="Field user provider ID (admin override)"
    ),
    view_scope: ViewScope = Query(
        ViewScope.REGION,
        description="Directory visibility scope: alignment, ecosystem, or all",
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """Get CRM interaction history for a specific HCP or site/HCO."""
    try:
        if (hcp_mdm_id is None) == (site_mdm_id is None):
            raise HTTPException(
                status_code=400,
                detail="Provide exactly one of hcp_mdm_id or site_mdm_id",
            )

        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)
        interactions = await field_insights.interaction_history(
            effective_provider_id,
            hcp_mdm_id=hcp_mdm_id,
            site_mdm_id=site_mdm_id,
            view_scope=view_scope.value,
        )

        logger.info(
            f"Returning {len(interactions)} CRM interactions for provider "
            f"{effective_provider_id} and "
            f"{'HCP ' + str(hcp_mdm_id) if hcp_mdm_id is not None else 'site ' + str(site_mdm_id)}"
        )

        return StandardResponse.success(data=interactions)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching post_call interaction history: {e}")
        raise HTTPException(
            status_code=500, detail="Failed to fetch interaction history"
        )


@hcp_router.get("/site/{site_mdm_id}", response_model=SiteDetailResponse)
async def get_site_detail(
    site_mdm_id: int,
    provider_user_id: Optional[str] = Query(
        None, description="Field user provider ID (admin override)"
    ),
    view_scope: ViewScope = Query(
        ViewScope.REGION,
        description="Directory visibility scope: alignment, ecosystem, or all",
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """
    Get detailed profile for a single site by site MDM ID.

    Non-admin users can only access sites in their own ecosystem. Admin users
    (tenant_admin, acme_admin, system_admin) can pass provider_user_id to
    look up any field user's sites.
    """
    try:
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)

        site = field_insights.get_site(
            provider_user_id=effective_provider_id,
            site_mdm_id=site_mdm_id,
            view_scope=view_scope.value,
        )

        if site is None:
            raise HTTPException(
                status_code=404,
                detail=f"Site with MDM ID {site_mdm_id} not found",
            )

        return site

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching site detail for {site_mdm_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch site detail")


@hcp_router.get("/{hcp_mdm_id}", response_model=HCPDetailResponse)
async def get_hcp_detail(
    hcp_mdm_id: int,
    provider_user_id: Optional[str] = Query(
        None, description="Field user provider ID (admin override)"
    ),
    view_scope: ViewScope = Query(
        ViewScope.REGION,
        description="Directory visibility scope: alignment, ecosystem, or all",
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """
    Get detailed profile for a single HCP by MDM ID.

    Non-admin users can only access HCPs in their own territory. Admin users
    (tenant_admin, acme_admin, system_admin) can pass provider_user_id to
    look up any field user's HCPs.
    """
    try:
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)

        hcp = field_insights.get_hcp(
            provider_user_id=effective_provider_id,
            hcp_mdm_id=hcp_mdm_id,
            view_scope=view_scope.value,
        )

        if hcp is None:
            raise HTTPException(
                status_code=404,
                detail=f"HCP with MDM ID {hcp_mdm_id} not found",
            )

        return hcp

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching HCP detail for {hcp_mdm_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch HCP detail")
