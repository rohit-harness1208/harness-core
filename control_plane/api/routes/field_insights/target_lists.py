"""REST endpoints for the saved Custom Target Lists view/delete tab.

Generic and tenant-agnostic — mounted unconditionally. Building/saving lists
happens in the chat/voice flow (the ``build_target_list`` workflow tool); this
router only lists, fetches (verbatim snapshot), and deletes.

Copied from ``target_lists.routes.target_lists``. Same paths, methods, status
codes and bodies. Changes: the current user comes from ``get_current_user``
(behind the ``protected`` group) instead of ``get_required_user``; the work goes
through ``FieldInsights`` (``get_field_insights``), and a refusal it raises
(``RequestRejected``) becomes the same ``HTTPException`` (``as_http``); the
request body model lives in ``api/schemas/field_insights.py``.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_field_insights
from control_plane.api.routes.field_insights._shared import as_http
from control_plane.api.schemas.field_insights import SaveTargetListBody
from control_plane.auth import User
from control_plane.auth.dependencies import get_current_user
from control_plane.features.field_insights import FieldInsights

logger = get_logger(__name__)

target_lists_router = APIRouter(prefix="/target-lists", tags=["target-lists"])

# HQ/admin callers view a specific rep's lists by passing their login handle
# (the same key build_target_list saves under). Access is gated in the service.
_TAM_QUERY = Query(
    None,
    description="TAM login handle (provider_user_id) to view; HQ/admin only.",
)


@target_lists_router.post("")
async def save_target_list(
    body: SaveTargetListBody,
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """Persist a previewed target list. Additive, non-LLM trigger — the same
    write ``build_target_list(save_as=...)`` performs, from an FE action."""
    name = body.name.strip()
    if not name:
        # min_length=1 passes on whitespace; reject blank names after stripping.
        raise HTTPException(status_code=422, detail="Target list name cannot be blank.")
    with as_http():
        return field_insights.save_target_list(
            user,
            name=name,
            snapshot=body.snapshot,
            filter_spec=body.filter_spec,
            count=body.count,
            tam_user_id=body.tam_user_id,
        )


@target_lists_router.get("")
async def list_target_lists(
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
    tam_user_id: Optional[str] = _TAM_QUERY,
):
    """List saved target lists (summaries, newest first) for the rep — or, for
    HQ/admin callers, for the ``tam_user_id`` they're viewing."""
    with as_http():
        return {"data": field_insights.list_target_lists(user, tam_user_id)}


@target_lists_router.get("/{list_id}")
async def get_target_list(
    list_id: str,
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
    tam_user_id: Optional[str] = _TAM_QUERY,
):
    """Return one saved list with its frozen snapshot rendered verbatim."""
    with as_http():
        result = field_insights.get_target_list(user, list_id, tam_user_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Target list not found")
    return result


@target_lists_router.delete("/{list_id}")
async def delete_target_list(
    list_id: str,
    user: User = Depends(get_current_user),
    field_insights: FieldInsights = Depends(get_field_insights),
    tam_user_id: Optional[str] = _TAM_QUERY,
):
    """Delete one of the rep's saved lists."""
    with as_http():
        deleted = field_insights.delete_target_list(user, list_id, tam_user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Target list not found")
    return {"success": True, "id": list_id}
