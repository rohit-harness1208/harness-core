"""
v2 Alignment search routes.

Mounted at ``/api/v2/alignments``. Keyword-searches a field user's *current*
HCP/HCO (site) alignment — for typeahead / add-to-X search flows. Unlike
``/api/v2/hcp`` (the full directory list, with a ``view_scope`` toggle that
can widen beyond alignment), this endpoint is always alignment-scoped.

Copied from ``hcp_directory.routes.alignments_v2``. Same paths, methods, status
codes and bodies. Changes: the current user comes from ``get_current_user``
(behind the ``protected`` group) instead of ``get_required_user``; the work goes
through ``FieldInsights`` (``get_field_insights``); ``UnknownProvider`` comes
from call_logging's public package; the tenant is the deployment's data
tenant (``tenant_key()``), never the user's own; ``StandardResponse`` is the
api copy.
"""

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_field_insights
from control_plane.api.middleware.response_transformer import StandardResponse
from control_plane.api.routes.field_insights._shared import _resolve_provider_user_id
from control_plane.auth import User
from control_plane.auth.dependencies import get_current_user
from control_plane.features.call_logging import UnknownProvider
from control_plane.features.field_insights import AlignmentEntityType, FieldInsights
from control_plane.tenancy import tenant_key

alignments_router = APIRouter(prefix="/v2/alignments", tags=["alignments-v2"])
logger = get_logger(__name__)


@alignments_router.get("")
async def search_alignments(
    entity_type: AlignmentEntityType = Query(
        ...,
        description="Entity to search within the field user's alignment: HCP or HCO",
    ),
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    limit: int = Query(20, ge=1, le=100, description="Records per page (max 100)"),
    search: str = Query(None, description="Search keyword"),
    provider_user_id: Optional[str] = Query(
        None, description="Field user provider ID (admin override)"
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """Paginated, keyword-searchable list of the field user's aligned HCPs/HCOs."""
    try:
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)

        # search_alignments runs a fully synchronous DB query (SyncSessionLocal) —
        # offload it to a worker thread so a slow query blocks only that thread,
        # not the whole event loop (which would stall every other request on this
        # worker and can trip gunicorn's worker-timeout watchdog under load).
        result = await asyncio.to_thread(
            field_insights.search_alignments,
            provider_user_id=effective_provider_id,
            entity_type=entity_type.value,
            page=page,
            limit=limit,
            search=search,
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
        logger.error(f"[v2] Error searching {entity_type.value} alignments: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to search {entity_type.value} alignments"
        )


@alignments_router.get("/hco-hierarchy")
async def search_hco_hierarchy(
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    limit: int = Query(20, ge=1, le=100, description="Records per page (max 100)"),
    search: str = Query(..., min_length=1, description="Search keyword"),
    provider_user_id: Optional[str] = Query(
        None, description="Field user provider ID (admin override)"
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """HCO-only search across the account's full L2-L5 corporate lineage —
    matches the account's own name/city, or any of its intermediate owners
    (L3/L4) or top corporate parent (L5) — not just the account's own name.
    """
    try:
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)

        # Same reasoning as search_alignments above — offload the sync DB call.
        result = await asyncio.to_thread(
            field_insights.search_hco_hierarchy,
            provider_user_id=effective_provider_id,
            page=page,
            limit=limit,
            search=search,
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
        logger.error(f"[v2] Error searching HCO hierarchy: {e}")
        raise HTTPException(status_code=500, detail="Failed to search HCO hierarchy")


@alignments_router.get("/live")
async def search_live_crm_directory(
    entity_type: AlignmentEntityType = Query(
        ..., description="Entity to search: HCP or HCO"
    ),
    search: Optional[str] = Query(
        None,
        description="Search keyword. Blank/omitted lists the tenant's "
        "HCP/HCO directory alphabetically instead of matching by name.",
    ),
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    limit: int = Query(20, ge=1, le=100, description="Records per page (max 100)"),
    provider_user_id: Optional[str] = Query(
        None, description="Field user provider ID (admin override)"
    ),
    hco_id: Optional[str] = Query(
        None,
        description="HCP listings only: the selected HCO's `value`. Order becomes "
        "affiliated & in-territory, the rest of the territory, affiliated & "
        "out-of-territory, then everyone else. Affiliated rows carry "
        "`is_affiliated: true`.",
    ),
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """Live-CRM HCP/HCO directory search — a NEW, additional endpoint alongside
    the existing (DB-table-backed, stale) ``GET /v2/alignments``.

    NOT scoped to any rep's territory/alignment — every page (blank or
    searched query alike) comes from the same DB-backed, tenant-wide listing
    over ``external_crm_mappings`` (see ``_live_db_accounts``): a blank
    ``search`` lists that entity_type's mappings alphabetically by name; a
    non-blank ``search`` fuzzy-matches (pg_trgm) by name instead. Only the
    matched/listed PAGE is then enriched live from Salesforce — city/state/zip
    via a batched ``Address_vod__c`` lookup, plus ``specialty`` for HCP rows and
    ``account_level``/``account_level_code`` (the OPAL L1-L5 tag) for HCO rows
    (``{value, label, city, state, zip, specialty, account_level,
    account_level_code}`` — each key simply absent when unknown/not
    applicable). ``account_level`` is CRM's raw picklist value, e.g.
    ``"L2–Clinics/Group Practice"`` — note the EN DASH (U+2013), not an ASCII
    hyphen — and ``account_level_code`` the bare ``"L2"``. Rows carry the
    MDM/external id (NOT the
    Salesforce Account Id) so they stay compatible with
    ``pre_selected_context`` (see ``_live_db_accounts``'s docstring).

    Paginated server-side via real SQL ``LIMIT``/``OFFSET`` — ``total``/
    ``pages`` are derived from whether the requested page came back full
    (another page may exist) rather than a separate, expensive ``COUNT()``
    round-trip.

    Response: ``{code, success, message: {data: [...]}, count, pagination:
    {total, page, limit, pages}}`` — same envelope shape as ``StandardResponse.
    paginated`` (matches the existing ``/v2/alignments`` convention), but this
    is a NEW response shape for the row objects themselves — do not assume it
    matches the old ``hcp_alignment``-backed rows (e.g. no HCO linkage on HCP
    rows, no ``total_number_of_hcp`` on HCO rows).
    """
    try:
        tenant = tenant_key()
        query = (search or "").strip()
        effective_provider_id = _resolve_provider_user_id(user, provider_user_id)

        data, has_more = await field_insights.ranked_accounts(
            tenant,
            entity_type,
            query,
            page,
            limit,
            effective_provider_id,
            hco_id=hco_id or "",
        )
        # No cheap true total (that would need a separate COUNT() query) —
        # derive just enough of a total for StandardResponse.paginated's
        # `pages` math to report another page exists iff this page came back
        # full.
        offset = (page - 1) * limit
        total = offset + len(data) + (1 if has_more else 0)
        return StandardResponse.paginated(
            data=data, total=total, page=page, limit=limit
        )

    except HTTPException:
        raise
    except UnknownProvider as e:
        logger.error(f"[v2] Unsupported CRM provider for live directory search: {e}")
        raise HTTPException(status_code=400, detail="Unsupported CRM provider")
    except Exception as e:
        logger.error(
            f"[v2] Error searching live CRM directory ({entity_type.value}): {e}"
        )
        raise HTTPException(
            status_code=500,
            detail=f"Failed to search live CRM {entity_type.value} directory",
        )
