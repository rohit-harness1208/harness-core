"""The capability and needs stage of the gate.

Every declared capability is evaluated by the ``PolicyEngine`` (data rules,
default deny). ``allow`` passes; ``ask`` goes to the ``Approver`` with the
version's content hash (phase 1: ``DenyAllApprover``, so risky capabilities are
refused with a clear reason); ``deny`` refuses. An approval from the agent's own
identity never counts. Needs must be ones the harness injects safely.
"""

from __future__ import annotations

from control_plane.agent.adaptive.domain.capability import Capability, op_class_of
from control_plane.agent.adaptive.domain.policy import (
    FORBIDDEN_APPROVERS,
    Effect,
    PolicyEngine,
    Subject,
)
from control_plane.agent.adaptive.domain.report import Violation
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.ports import ApprovalRequest, Approver

#: Session values a created tool may declare (each is filled by the injector;
#: the conversation and voice-only values are left out on purpose).
ALLOWED_NEEDS = frozenset(
    {
        "user",
        "selected_rep",
        "tenant",
        "persona",
        "user_email",
        "source",
        "latitude",
        "longitude",
    }
)
CTX_PREFIX = "_ctx_"
#: The one violation that is not a refusal: a person can still approve.
PENDING_RULE = "approval_pending"


async def check_policy(
    version: ToolVersion,
    scope: Scope,
    engine: PolicyEngine,
    approver: Approver,
) -> list[Violation]:
    found: list[Violation] = []
    for need in version.needs:
        if need not in ALLOWED_NEEDS:
            found.append(
                Violation(
                    "need_not_allowed",
                    f"need {need!r} is not available to created tools",
                    f"declare only: {sorted(ALLOWED_NEEDS)}",
                )
            )
    for name in version.args_schema.get("properties", {}):
        if name.startswith(CTX_PREFIX):
            found.append(
                Violation(
                    "reserved_argument",
                    f"argument {name!r} uses the reserved prefix {CTX_PREFIX!r}",
                    "rename the argument",
                )
            )
    capabilities = sorted(version.capability_set, key=lambda c: c.value)
    op_class = op_class_of(capabilities)
    for capability in capabilities:
        decision = engine.evaluate(Subject(capability.value, op_class))
        if decision.effect is Effect.ALLOW:
            continue
        if decision.effect is Effect.DENY:
            found.append(_refused(capability, decision.reason))
            continue
        approval = await approver.decide(
            ApprovalRequest(scope, version.name, version.hash, version.capabilities)
        )
        if (
            approval.approved
            and approval.approver
            and not any(
                part in FORBIDDEN_APPROVERS for part in approval.approver.split("+")
            )
        ):
            continue
        if approval.pending:
            found.append(
                Violation(
                    PENDING_RULE,
                    f"capability {capability.value!r} needs a person's approval "
                    f"bound to this version: {approval.reason}",
                    "tell the user it waits for approval; you cannot approve it",
                )
            )
            continue
        found.append(_refused(capability, approval.reason or decision.reason))
    return found


def _refused(capability: Capability, reason: str) -> Violation:
    return Violation(
        "capability_refused",
        f"capability {capability.value!r} is refused: {reason}",
        "remove it from capabilities and build the tool without it "
        "(phase 1 allows only 'compute', 'ui.html', 'ui.react', 'ui.declarative' and 'ui.mcp_app')",
    )


__all__ = ["ALLOWED_NEEDS", "CTX_PREFIX", "PENDING_RULE", "check_policy"]
