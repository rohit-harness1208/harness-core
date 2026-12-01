"""Errors of the adaptive harness.

Every error is machine-readable: a stable ``code``, a ``message`` saying what
failed and a ``hint`` saying how to fix it. The ``tool`` meta-tool hands
``to_dict()`` to the model as is, so a refusal teaches instead of just
refusing.
"""

from __future__ import annotations

from typing import Any, ClassVar, Mapping, Optional


class AdaptiveError(Exception):
    """Base of every error the harness raises on purpose."""

    code: ClassVar[str] = "adaptive_error"

    def __init__(
        self,
        message: str,
        *,
        hint: str = "",
        details: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint:
            body["hint"] = self.hint
        body.update(self.details)
        return body


class InvalidRequest(AdaptiveError):
    """The request is malformed (a missing, mistyped or out-of-range field)."""

    code = "invalid_request"


class InvalidName(InvalidRequest):
    code = "invalid_name"


class UnknownCapability(InvalidRequest):
    code = "unknown_capability"


class ToolNotFound(AdaptiveError):
    code = "tool_not_found"


class VersionNotFound(AdaptiveError):
    code = "version_not_found"


class AlreadyExists(AdaptiveError):
    code = "already_exists"


class NoIdentity(AdaptiveError):
    """No tenant or user: nothing can be stored (fail closed)."""

    code = "no_identity"


class NotPermitted(AdaptiveError):
    code = "not_permitted"


class GateRejected(AdaptiveError):
    """The gate refused a version (violations and failed tests attached)."""

    code = "gate_rejected"


class IllegalTransition(AdaptiveError):
    """A lifecycle move the transition table does not allow."""

    code = "illegal_transition"


class IntegrityError(AdaptiveError):
    """Stored content does not match its hash, or a log is corrupt."""

    code = "integrity_error"


class HashMismatch(IntegrityError):
    code = "hash_mismatch"


class ConcurrencyConflict(AdaptiveError):
    """The scope changed between reading and writing it."""

    code = "conflict"


class ApprovalConflict(NotPermitted):
    """The approval changed between reading it and writing it (another approver
    or process got there first). The loser re-reads; a settled approval then
    refuses it as already resolved."""

    code = "approval_conflict"


class WriteBlocked(AdaptiveError):
    """An identical write is already unsettled; this one must not be sent."""

    code = "write_blocked"

    def __init__(self, blocker: str) -> None:
        super().__init__(
            f"an identical write is still unsettled (call {blocker})",
            hint="it is settled by a read-back, never retried",
        )
        self.blocker = blocker


__all__ = [
    "AdaptiveError",
    "AlreadyExists",
    "ApprovalConflict",
    "ConcurrencyConflict",
    "WriteBlocked",
    "GateRejected",
    "HashMismatch",
    "IllegalTransition",
    "IntegrityError",
    "InvalidName",
    "InvalidRequest",
    "NoIdentity",
    "NotPermitted",
    "ToolNotFound",
    "UnknownCapability",
    "VersionNotFound",
]
