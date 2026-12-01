"""Approval of a tool version, as a pure state machine.

An ``ApprovalRecord`` is bound to ONE ``{tool, version, content hash,
capability set, scope}``; approving it approves exactly that. Rules (ported
from harness-next ``AuthoringService.approve`` and the owner's formal model):

- the agent's own identity can never approve (``FORBIDDEN_APPROVERS``), nor can
  the tool's author (separation of duties);
- a write-class tool needs a second approver, distinct from the first;
- it expires on the monotonic clock only (a wall clock stepping back must not
  revive it), and expiry is checked before anything else;
- it is single use: once ``approved`` (all roles in), ``denied``, ``expired``
  or ``cancelled`` it never changes again, and a resolve of a settled record
  fails.
"""

from __future__ import annotations

import dataclasses
import unicodedata
from enum import StrEnum
from typing import Iterable

from control_plane.agent.adaptive.domain.capability import Capability
from control_plane.agent.adaptive.domain.errors import NotPermitted
from control_plane.agent.adaptive.domain.policy import FORBIDDEN_APPROVERS

ROLE_FIRST = "approver"
ROLE_SECOND = "second_approver"


class ApprovalState(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


def required_roles(capabilities: Iterable[str]) -> tuple[str, ...]:
    """One approver, and a second one for anything that writes."""
    if Capability.WRITE_EXTERNAL.value in set(capabilities):
        return (ROLE_FIRST, ROLE_SECOND)
    return (ROLE_FIRST,)


def same_person(a: str, b: str) -> bool:
    """Identity equality that ignores case, surrounding space and Unicode
    compatibility forms (``Alice@x.com``, ``alice@x.com ``, fullwidth letters)."""
    return _identity(a) == _identity(b)


def _identity(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().casefold()


def check_approver(by: str, author: str) -> None:
    if not isinstance(by, str) or not by.strip():
        raise NotPermitted("an approval needs a named approver")
    if _identity(by) in FORBIDDEN_APPROVERS:
        raise NotPermitted(f"{by!r} may not approve (the agent cannot approve)")
    if author and same_person(by, author):
        raise NotPermitted(
            "the author of a tool cannot approve it",
            hint="another person must approve",
        )


class ApprovalExpired(NotPermitted):
    """Carries the expired record so the caller can persist the new state
    before reporting it."""

    def __init__(self, record: ApprovalRecord) -> None:
        super().__init__(
            f"approval {record.approval_id} expired",
            hint="the agent must ask for a new approval",
        )
        self.record = record


@dataclasses.dataclass(frozen=True)
class ApprovalRecord:
    approval_id: str
    tenant: str
    author: str
    tool: str
    version: int
    hash: str
    capabilities: tuple[str, ...]
    hosts: tuple[str, ...]
    credential: str
    roles: tuple[str, ...]
    expires_at_ms: int  # monotonic
    created_ms: int  # wall clock, for display only
    run_id: str = ""
    state: ApprovalState = ApprovalState.PENDING
    approvals: tuple[tuple[str, str], ...] = ()  # (role, by)

    @property
    def pending(self) -> bool:
        return self.state is ApprovalState.PENDING

    @property
    def next_role(self) -> str:
        return self.roles[len(self.approvals)]

    def expired(self, monotonic_ms: int) -> bool:
        return monotonic_ms > self.expires_at_ms

    def _require_pending(self, monotonic_ms: int) -> None:
        if self.pending and self.expired(monotonic_ms):
            raise ApprovalExpired(
                dataclasses.replace(self, state=ApprovalState.EXPIRED)
            )
        if not self.pending:
            raise NotPermitted(
                f"approval {self.approval_id} is already {self.state.value}",
                hint="an approval resolves once; the agent must ask for a new one",
            )

    def approve(self, by: str, monotonic_ms: int) -> ApprovalRecord:
        self._require_pending(monotonic_ms)
        check_approver(by, self.author)
        if any(same_person(prior, by) for _, prior in self.approvals):
            raise NotPermitted(
                f"{by!r} already approved; a second, different approver is required"
            )
        approvals = (*self.approvals, (self.next_role, by))
        done = len(approvals) == len(self.roles)
        return dataclasses.replace(
            self,
            approvals=approvals,
            state=ApprovalState.APPROVED if done else ApprovalState.PENDING,
        )

    def deny(self, by: str, monotonic_ms: int) -> ApprovalRecord:
        self._require_pending(monotonic_ms)
        check_approver(by, self.author)
        return dataclasses.replace(self, state=ApprovalState.DENIED)

    def cancel(self) -> ApprovalRecord:
        if not self.pending:
            return self
        return dataclasses.replace(self, state=ApprovalState.CANCELLED)

    def expire(self) -> ApprovalRecord:
        return dataclasses.replace(self, state=ApprovalState.EXPIRED)


__all__ = [
    "ApprovalExpired",
    "ApprovalRecord",
    "ApprovalState",
    "ROLE_FIRST",
    "ROLE_SECOND",
    "check_approver",
    "required_roles",
]
