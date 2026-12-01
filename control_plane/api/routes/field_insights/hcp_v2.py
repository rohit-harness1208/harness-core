"""
v2 HCP Directory routes.

Mounted at ``/api/v2/hcp``. Same query parameters as v1 but returns
tenant-agnostic response models with ``tenant_metrics`` arrays.

Copied from ``hcp_directory.routes.hcp_v2``. Same paths, methods, status codes
and bodies. Changes: the current user comes from ``get_current_user`` (behind
the ``protected`` group) instead of ``get_required_user``; the work goes through
``FieldInsights`` (``get_field_insights``, also passed to the filter check);
``StandardResponse`` is the api copy.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from libs.data_models.hcp.hcp_models_v2 import (
    HCPDetailResponseV2,
    SiteDetailResponseV2,
)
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

hcp_v2_router = APIRouter(prefix="/v2/hcp", tags=["hcp-v2"])
logger = get_logger(__name__)


def _validate_list_filters(
    requested: dict, view_scope: str, field_insights: FieldInsights
) -> None:
    """Reject a filter the tenant does not declare, or one used out of scope.

    Validated against the tenant's OWN ``list_filters`` descriptors — the same list
    the frontend renders from — so there is exactly one source of truth for which
    filters exist and where they apply. Two consequences:

    * a tenant that declares no such filters rejects these params instead of
      passing them to a provider whose ``get_all_hcps`` never accepted them;
    * the targeting filters read ``field_hcp_alignment``, which is only joined for
      the alignment scopes, so on the "All" tab DEP / Call Plan are **undefined
      rather than false**. Failing loudly beats silently returning an unfiltered
      page that looks filtered.

    422 matches the existing precedent for a bad filter token in
    ``smart_routing/routes/territory.py``.
    """
    active = {k: v for k, v in requested.items() if v is not None}
    if not active:
        return

    declared = {f["key"]: f for f in (field_insights.list_filters_v2() or [])}
    for key in active:
        descriptor = declared.get(key)
        if descriptor is None:
            raise HTTPException(
                status_code=422,
                detail=f"Filter '{key}' is not available for this tenant.",
            )
        scopes = descriptor.get("scopes") or []
        if scopes and view_scope not in scopes:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Filter '{key}' is not available in view_scope "
                    f"'{view_scope}'. Allowed: {', '.join(sorted(scopes))}."
                ),
            )


@hcp_v2_router.get("")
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
    dep_target: Optional[bool] = Query(
        None,
        description=(
            "Filter by DEP target. Omit for no filter; false selects non-targets. "
            "Alignment scopes only (see GET response `filters`)."
        ),
    ),
    call_plan_target: Optional[bool] = Query(
        None,
        description=(
            "Filter by Call Plan target. Omit for no filter; false selects "
            "non-targets. Alignment scopes only."
        ),
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """Paginated list of HCPs or sites (v2 response shape)."""
    try:
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)
        _validate_list_filters(
            {
                "dep_target": dep_target,
                "call_plan_target": call_plan_target,
            },
            view_scope.value,
            field_insights,
        )

        if entity_type == EntityType.SITE:
            effective_sort_order = (sort_order or SortOrder.ASC).value
            result = field_insights.list_sites_v2(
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
            result = field_insights.list_hcps_v2(
                provider_user_id=effective_provider_id,
                page=page,
                limit=limit,
                search=search,
                specialty=specialty,
                sort_by=sort_by or "last_interaction_date",
                sort_order=effective_sort_order,
                view_scope=view_scope.value,
                dep_target=dep_target,
                call_plan_target=call_plan_target,
            )

        return StandardResponse.paginated(
            data=result["data"],
            total=result["total"],
            page=result["page"],
            limit=result["limit"],
            # Additive: config-driven list-view tabs (same field for hcp and site).
            tabs=field_insights.list_tabs_v2(),
            # Additive sibling of `tabs`: the filter bar the FE should render, with
            # the scopes each filter applies in. Omitted when the tenant has none.
            filters=field_insights.list_filters_v2(),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[v2] Error fetching {entity_type.value} list: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to fetch {entity_type.value} list"
        )


@hcp_v2_router.get("/specialties")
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
    """Sorted list of unique HCP specialties (unchanged from v1)."""
    try:
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)
        specialties = field_insights.hcp_specialties_v2(
            effective_provider_id,
            view_scope=view_scope.value,
        )
        return StandardResponse.success(data=specialties)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[v2] Error fetching specialties: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch specialties")


@hcp_v2_router.get("/site/{site_mdm_id}", response_model=SiteDetailResponseV2)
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
    """Site detail with tenant_metrics (v2 response shape)."""
    try:
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)
        site = field_insights.get_site_v2(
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
        logger.error(f"[v2] Error fetching site detail for {site_mdm_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch site detail")


@hcp_v2_router.get("/{hcp_mdm_id}", response_model=HCPDetailResponseV2)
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
    """HCP detail with tenant_metrics (v2 response shape)."""
    try:
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)
        hcp = field_insights.get_hcp_v2(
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
        logger.error(f"[v2] Error fetching HCP detail for {hcp_mdm_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch HCP detail")
