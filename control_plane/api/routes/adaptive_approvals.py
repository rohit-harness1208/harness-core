"""``/adaptive/approvals``: where a person approves an agent-built tool.

Mounted only when ``ADAPTIVE_TRUST_ENABLED`` is on (so the default route list
is unchanged). It sits in the ``protected`` group (a signed-in user) and needs
an admin role on top: the approver is always a signed-in person. The agent can
never reach this route (it has no credentials) and its own identities are
refused by the approval record itself; a generated card can not offer an
approval either (the card policy forbids buttons, inputs and links).

An approval is bound to one tool version's content hash, so the request here
carries the hash the approver was shown and the route refuses a mismatch.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from control_plane.agent.adaptive.domain.errors import AdaptiveError, NotPermitted
from control_plane.agent.adaptive.trust.approvals import ApprovalService
from control_plane.agent.kernel import current_kernel
from control_plane.auth.dependencies import AdminUser, CurrentTenant

adaptive_approvals_router = APIRouter(
    prefix="/adaptive/approvals", tags=["adaptive-approvals"]
)


def get_approval_service() -> ApprovalService:
    """The running adaptive agent's approval service (404 when it is off)."""
    services = getattr(current_kernel().runtime, "services", None)
    trust = getattr(services, "trust", None)
    if trust is None:
        raise HTTPException(status_code=404, detail="approvals are not enabled")
    return trust.approvals


Service = Annotated[ApprovalService, Depends(get_approval_service)]


class ResolveRequest(BaseModel):
    decision: Literal["approve", "deny"]
    #: the content hash the approver was shown (a prefix of 12+ chars is enough)
    hash: str = Field(min_length=12)
    reason: str = Field(default="", max_length=500)


def _view(record: Any) -> dict[str, Any]:
    return {
        "approval_id": record.approval_id,
        "tool": record.tool,
        "version": record.version,
        "hash": record.hash,
        "capabilities": list(record.capabilities),
        "hosts": list(record.hosts),
        "credential": record.credential,
        "needs": list(record.roles),
        "approved_by": [{"role": r, "by": w} for r, w in record.approvals],
        "state": record.state.value,
        "author": record.author,
    }


def _identities(user: Any) -> tuple[str, tuple[str, ...]]:
    """The approver's id and every other id the same person is known by (the
    author may be recorded under any of them)."""
    ids = tuple(
        dict.fromkeys(
            str(v)
            for v in (getattr(user, "sub", None), getattr(user, "id", None), user.email)
            if v
        )
    )
    return ids[0], ids[1:]


@adaptive_approvals_router.get("")
async def list_pending(
    user: AdminUser,
    tenant: CurrentTenant,
    service: Service,
    include: Literal["", "review"] = "",
) -> dict[str, Any]:
    """Pending approvals; ``?include=review`` returns each as the full
    approver-facing review payload instead of the short summary."""
    if include == "review":
        viewer = _identities(user)
        return {
            "approvals": await service.pending_surfaces(
                tenant.data_tenant, (viewer[0], *viewer[1])
            )
        }
    return {"approvals": [_view(r) for r in await service.pending(tenant.data_tenant)]}


@adaptive_approvals_router.get("/{approval_id}/review")
async def review_approval(
    approval_id: str, user: AdminUser, tenant: CurrentTenant, service: Service
) -> dict[str, Any]:
    """The review payload (see ``domain/review.py``): what the version may do,
    the code and its diff against the version it replaces, who has approved,
    and the expiry on server time. Another tenant's approval is a 404."""
    viewer = _identities(user)
    try:
        return await service.review_surface(
            tenant.data_tenant, approval_id, (viewer[0], *viewer[1])
        )
    except AdaptiveError as error:
        raise HTTPException(status_code=404, detail=error.message) from None


@adaptive_approvals_router.get("/{approval_id}")
async def get_approval(
    approval_id: str, user: AdminUser, tenant: CurrentTenant, service: Service
) -> dict[str, Any]:
    try:
        record = await service.describe(tenant.data_tenant, approval_id)
        # the approver reads the stored code and declared operations, not a summary
        return {
            **_view(record),
            "review": await service.review(tenant.data_tenant, approval_id),
        }
    except AdaptiveError as error:
        raise HTTPException(status_code=404, detail=error.message) from None


@adaptive_approvals_router.post("/{approval_id}/resolve")
async def resolve(
    approval_id: str,
    body: ResolveRequest,
    user: AdminUser,
    tenant: CurrentTenant,
    service: Service,
) -> dict[str, Any]:
    by, aliases = _identities(user)
    try:
        record = await service.describe(tenant.data_tenant, approval_id)
        if not record.hash.startswith(body.hash):
            raise HTTPException(
                status_code=409,
                detail="the hash does not match this approval's version; "
                "reload it and review what changed",
            )
        return await service.resolve(
            approval_id,
            approve=body.decision == "approve",
            by=by,
            aliases=aliases,
            tenant=tenant.data_tenant,
            reason=body.reason,
        )
    except HTTPException:
        raise
    except NotPermitted as error:
        raise HTTPException(status_code=403, detail=error.message) from None
    except AdaptiveError as error:
        raise HTTPException(status_code=404, detail=error.message) from None


__all__ = ["adaptive_approvals_router", "get_approval_service"]
