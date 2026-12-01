"""Promoting a user's tool to the tenant (pure).

A user's tool becomes readable by everyone in the tenant only through an
admin's decision, which is an event. The decision is checked here: the role is
``admin``, the approver is neither the agent (``FORBIDDEN_APPROVERS``) nor the
author or the owning user, and the version is the one that serves. The plan is
the events to append to the tenant log (the copy: draft, tested, active, with
any older tenant version deprecated) and to the user's log (the decision).
Every id is derived from ``promotion_id``, so a retry appends nothing twice.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from control_plane.agent.adaptive.domain.errors import (
    AlreadyExists,
    NotPermitted,
    ToolNotFound,
)
from control_plane.agent.adaptive.domain.events import (
    Event,
    ToolPromotion,
    ToolTested,
    ToolVersionEvent,
)
from control_plane.agent.adaptive.domain.policy import FORBIDDEN_APPROVERS
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolRecord

ADMIN_ROLE = "admin"


@dataclasses.dataclass(frozen=True)
class PromotionDecision:
    """An admin's decision, supplied by the host (never by the model)."""

    approver: str
    role: str = ADMIN_ROLE
    reason: str = ""


@dataclasses.dataclass(frozen=True)
class PromotionResult:
    tool: str
    hash: str
    tenant_version: int
    #: True when this ``promotion_id`` had already been applied (nothing new stored).
    replayed: bool = False


@dataclasses.dataclass(frozen=True)
class PromotionPlan:
    tenant_events: list[Event]
    user_events: list[Event]
    tenant_version: int


def tenant_event_id(promotion_id: str, step: str) -> str:
    return f"{promotion_id}:t:{step}"


def user_event_id(promotion_id: str) -> str:
    return f"{promotion_id}:u"


def check_decision(scope: Scope, decision: PromotionDecision, author: str) -> None:
    """Refuse a decision that is not a distinct admin's."""
    if scope.is_tenant:
        raise NotPermitted(
            "only a user's tool can be promoted",
            hint="this tool already lives at tenant scope",
        )
    approver = decision.approver
    if not approver or not approver.strip():
        raise NotPermitted("a promotion needs an approver", hint="supply an admin id")
    if approver.strip().lower() in FORBIDDEN_APPROVERS:
        raise NotPermitted(
            f"{approver!r} cannot approve a promotion",
            hint="a person with the admin role must decide",
        )
    if decision.role != ADMIN_ROLE:
        raise NotPermitted(
            "promotion to the tenant needs an admin decision",
            hint=f"the approver's role must be {ADMIN_ROLE!r}, not {decision.role!r}",
        )
    if approver in (scope.user_id, author):
        raise NotPermitted(
            "the author cannot approve their own promotion",
            hint="a different admin must decide",
        )


def plan_promotion(
    scope: Scope,
    tool: str,
    version_hash: str,
    decision: PromotionDecision,
    promotion_id: str,
    *,
    user_record: Optional[ToolRecord],
    tenant_record: Optional[ToolRecord],
    author: str,
) -> PromotionPlan:
    check_decision(scope, decision, author)
    if user_record is None or not user_record.entries:
        raise ToolNotFound(
            f"you have no tool named {tool!r}", hint="see tool(op='list')"
        )
    active = user_record.active
    if active is None or active.hash != version_hash:
        raise NotPermitted(
            f"only the active version of {tool!r} can be promoted",
            hint="promote the hash of the version that serves now",
        )
    existing = tenant_record.active if tenant_record else None
    if existing is not None and existing.hash == version_hash:
        raise AlreadyExists(
            f"{tool!r} with this exact content is already active for the tenant",
            hint="nothing to do",
        )
    number = tenant_record.next_number if tenant_record else 1
    content = active.to_dict()
    content["number"] = number
    content["parent_hash"] = existing.hash if existing else ""
    approver = decision.approver
    body = ToolPromotion(
        tool=tool,
        version=active.number,
        hash=version_hash,
        tenant_version=number,
        from_user=scope.user_id or "",
        author=author,
        approver=approver,
        role=decision.role,
        reason=decision.reason,
    )
    why = f"promoted from a user by {approver}"
    tenant_events = [
        Event(tenant_event_id(promotion_id, "promo"), body),
        Event(
            tenant_event_id(promotion_id, "draft"),
            ToolVersionEvent(
                tool,
                number,
                version_hash,
                "draft",
                by=approver,
                base_hash=existing.hash if existing else "",
                reason=why,
                content=content,
            ),
        ),
        Event(
            tenant_event_id(promotion_id, "tested"),
            ToolTested(
                tool,
                number,
                version_hash,
                True,
                {"promoted_from_user": True, "gate": "passed at user scope"},
            ),
        ),
        Event(
            tenant_event_id(promotion_id, "tested_state"),
            ToolVersionEvent(tool, number, version_hash, "tested", by=approver),
        ),
    ]
    if existing is not None:
        tenant_events.append(
            Event(
                tenant_event_id(promotion_id, "deprecate"),
                ToolVersionEvent(
                    tool,
                    existing.number,
                    existing.hash,
                    "deprecated",
                    by=approver,
                    reason="replaced by a promoted version",
                ),
            )
        )
    tenant_events.append(
        Event(
            tenant_event_id(promotion_id, "active"),
            ToolVersionEvent(tool, number, version_hash, "active", by=approver),
        )
    )
    return PromotionPlan(
        tenant_events, [Event(user_event_id(promotion_id), body)], number
    )


__all__ = [
    "ADMIN_ROLE",
    "PromotionDecision",
    "PromotionPlan",
    "PromotionResult",
    "check_decision",
    "plan_promotion",
    "tenant_event_id",
    "user_event_id",
]
