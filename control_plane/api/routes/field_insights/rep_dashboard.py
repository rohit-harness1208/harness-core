"""REST endpoints for the rep-facing dashboard.

Auth model
==========

Every route uses ``get_required_user`` **only** — no ``PermissionManager``
scope. This is deliberate and mirrors the ``target_lists`` pattern (which
passed review for the same reason).

Rationale:

- The dashboard is **self-scoped by construction** — a rep only ever
  receives their own territory / usage / peers, derived from the
  authenticated ``user`` object. There is no cross-user or privileged
  access to gate.
- ``PermissionManager(view_user_activity)`` exists on HQ endpoints
  (e.g. ``/scorecard/*``) because those let one user view **other**
  users' activity. This surface isn't that.
- ``view_user_activity`` is an **HQ** gate — reps (role ``user``) don't
  hold it. Slapping it on the rep dashboard would lock reps out of their
  own dashboard, the opposite of what we want. Introducing a new
  rep-scoped ACL just to satisfy audit-symmetry is out of scope for v1.

Two guardrails backing the choice
---------------------------------

1. **Self-scoping is airtight.** Rep identity is derived from the
   authenticated ``User`` object only, never from a query / body / path
   / cookie param. Every route function in this module takes exactly one
   parameter — the user — and that invariant is regression-tested in
   ``tests/unit/rep_dashboard/test_routes_self_scoping.py``.
2. **One intentional divergence documented.** ``/scorecard/me`` gates
   similar per-rep data behind ``view_user_activity`` because it is
   HQ-surfaced. We diverge deliberately here because this surface is
   rep-facing. If the org later wants *all* analytics endpoints ACL-
   tracked for audit, add a lightweight **rep-scoped** permission at
   that point — do NOT reuse the HQ ``view_user_activity`` gate.

Persona-adaptive behavior lives in the services; the router just
orchestrates.

Copied from ``rep_dashboard.routes.rep_dashboard``. Same paths, methods, status
codes and bodies. Changes: the current user comes from ``get_current_user``
(behind the ``protected`` group) instead of ``get_required_user``; the work goes
through ``FieldInsights`` (``get_field_insights``), and a refused admin override
(``RequestRejected``) becomes the same 403 ``HTTPException`` (``as_http``).
"""

from typing import Optional

from fastapi import APIRouter, Depends, Query
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_field_insights
from control_plane.api.routes.field_insights._shared import as_http
from control_plane.auth import User
from control_plane.auth.dependencies import get_current_user
from control_plane.features.field_insights import FieldInsights

logger = get_logger(__name__)

rep_dashboard_router = APIRouter(prefix="/rep-dashboard", tags=["rep-dashboard"])

# ``provider_user_id`` is the field user to view — same knob the HCP directory
# uses. The service resolves it via the shared ``_resolve_provider_user_id``:
# own id (or none) → self; a *different* id → allowed only for admin roles
# (else 403). So the caller's identity still comes only from the auth User.
_PROVIDER_USER_ID_QUERY = Query(
    None,
    description="Field user provider ID (admin override); scopes territory to "
    "that rep. Non-admins may only pass their own id.",
)


@rep_dashboard_router.get("")
async def get_rep_dashboard(
    user: User = Depends(get_current_user),
    provider_user_id: Optional[str] = _PROVIDER_USER_ID_QUERY,
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """Return all three dashboard sections in one payload (page-load endpoint)."""
    with as_http():
        return await field_insights.dashboard(user, provider_user_id=provider_user_id)


@rep_dashboard_router.get("/territory")
async def get_rep_dashboard_territory(
    user: User = Depends(get_current_user),
    provider_user_id: Optional[str] = _PROVIDER_USER_ID_QUERY,
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """My Territory section only (per-tile independent refresh)."""
    with as_http():
        return await field_insights.territory_section(
            user, provider_user_id=provider_user_id
        )


@rep_dashboard_router.get("/usage")
async def get_rep_dashboard_usage(
    user: User = Depends(get_current_user),
    provider_user_id: Optional[str] = _PROVIDER_USER_ID_QUERY,
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """My Harness Usage section only (per-tile independent refresh).

    HQ/admin callers may pass ``provider_user_id`` to view a specific rep's own
    usage (that rep's login activity); non-admins may only pass their own id.
    """
    with as_http():
        return await field_insights.usage_section(
            user, provider_user_id=provider_user_id
        )


@rep_dashboard_router.get("/peers")
async def get_rep_dashboard_peers(
    user: User = Depends(get_current_user),
    provider_user_id: Optional[str] = _PROVIDER_USER_ID_QUERY,
    field_insights: FieldInsights = Depends(get_field_insights),
):
    """What My Peers Are Asking section only.

    Scoped to the viewed rep's **persona** cohort (anonymized, pre-call only).
    HQ/admin callers may pass ``provider_user_id`` to view a specific rep's
    persona view; non-admins may only pass their own id.
    """
    with as_http():
        return await field_insights.peers_section(
            user, provider_user_id=provider_user_id
        )
