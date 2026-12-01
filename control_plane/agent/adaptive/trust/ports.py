"""Ports of the trust layer (approvals, secrets, identity, outcomes, audit).

Kept beside the adapters so the core ports stay small; everything here is an
ABC or Protocol and injectable. Nothing in this package reads the environment:
the deployment wires it from ``control_plane.config`` (off by default).
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Any, Mapping, Optional, Protocol

from control_plane.agent.adaptive.domain.approvals import ApprovalRecord
from control_plane.agent.adaptive.domain.events import Actor, EventBody
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.domain.writes import (
    PendingWrite,
    UnsettledWrite,
    Verdict,
    WriteOutcome,
)

# ---------- approvals ----------


class ToolApprovalStore(ABC):
    """Approval records by id (the id alone is what an approver's request
    carries, so the store spans scopes; the tenant is checked on every read)."""

    @abstractmethod
    async def put(self, record: ApprovalRecord, by: str = "") -> None:
        """Store the next state of a record. A durable store applies it only if
        it follows from what is stored (single use, one winner among racing
        approvers) and raises ``ApprovalConflict`` otherwise; ``by`` names the
        person for the history."""

    @abstractmethod
    async def get(self, approval_id: str) -> Optional[ApprovalRecord]: ...

    @abstractmethod
    async def for_version(
        self, tenant: str, tool: str, version_hash: str
    ) -> list[ApprovalRecord]: ...

    @abstractmethod
    async def pending(self, tenant: str) -> list[ApprovalRecord]: ...

    # for the startup job (sync; a durable store runs them in a worker thread)

    def pending_all(self) -> list[ApprovalRecord]:
        """Every pending record of every tenant."""
        return []

    def approved_all(self) -> list[ApprovalRecord]:
        return []

    def verify_all(self) -> int:
        """Verify histories and repair derived rows; returns how many were checked."""
        return 0


class ApprovalDesk(Protocol):
    """What the forge needs to park a version for approval and to cancel it."""

    async def open(
        self, scope: Scope, version: ToolVersion, run_id: Optional[str]
    ) -> ApprovalRecord: ...

    async def cancel(self, scope: Scope, tool: str, version_hash: str) -> None: ...


# ---------- secrets and identity ----------


@dataclasses.dataclass(frozen=True)
class CredentialSpec:
    """How the host injects a named credential: never visible to a tool.

    ``hosts`` is where the secret may be sent (the allowlist for this
    credential, narrower than the deployment's); ``obo`` makes the broker
    exchange the caller's identity for a short-lived delegated token instead of
    using a static value."""

    name: str
    hosts: tuple[str, ...]
    header: str = "Authorization"
    scheme: str = "Bearer"
    obo: bool = False
    audience: str = ""


class SecretSource(ABC):
    """Holds secret values; only the broker may call ``value``. ``spec`` and
    ``names`` are safe to show (no value)."""

    @abstractmethod
    def spec(self, name: str) -> Optional[CredentialSpec]: ...

    @abstractmethod
    def value(self, name: str) -> Optional[str]: ...

    @abstractmethod
    def names(self) -> tuple[str, ...]: ...

    @abstractmethod
    def all_values(self) -> tuple[str, ...]:
        """For the scrubber and the leak scan only."""


@dataclasses.dataclass(frozen=True)
class Principal:
    """Whose authority a call carries (set by the host, never by the model)."""

    user: str
    tenant: str


@dataclasses.dataclass(frozen=True)
class DelegatedToken:
    value: str = dataclasses.field(repr=False)
    expires_at_ms: int  # monotonic
    scopes: tuple[str, ...] = ()
    #: ``Bearer``, or ``DPoP`` when the token is sender-constrained
    token_type: str = "Bearer"
    #: the headers to inject (Authorization, and the DPoP proof); when empty
    #: the broker builds ``Authorization: <scheme> <value>`` itself
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict, repr=False)
    #: ties the result back to the exchange (audit "result" record)
    call_ref: str = ""


class OboExchanger(ABC):
    """On-behalf-of: swap the caller (``principal``) plus the acting agent
    (``actor``) for a short-lived token limited to ``audience`` and ``scopes``.
    A refusal means re-consent; there is no fallback identity."""

    @abstractmethod
    async def exchange(
        self,
        principal: Principal,
        actor: Actor,
        *,
        audience: str,
        scopes: tuple[str, ...],
    ) -> DelegatedToken: ...

    async def exchange_for_call(
        self,
        principal: Principal,
        actor: Actor,
        *,
        audience: str,
        method: str,
        url: str,
        body: Any = None,
    ) -> DelegatedToken:
        """The per-request form the broker calls (the request is known, so an
        adapter can bind the token to it and sign a DPoP proof). The default
        ignores the request."""
        return await self.exchange(principal, actor, audience=audience, scopes=())

    async def finish(self, call_ref: str, outcome: str, detail: str = "") -> None:
        """The upstream call finished (``applied`` or ``error``)."""

    async def report(
        self,
        principal: Principal,
        *,
        audience: str,
        url: str,
        status: int,
        headers: Mapping[str, str],
        final: bool,
    ) -> bool:
        """The upstream answered ``status``. True: it did not process the
        request and one retry with fresh credentials is safe."""
        return False


# ---------- upstream ----------


@dataclasses.dataclass(frozen=True)
class UpstreamRequest:
    host: str
    method: str
    path: str
    query: Mapping[str, str]
    headers: Mapping[str, str]
    body: Any = None
    timeout_s: float = 10.0
    max_response_bytes: int = 1_000_000


@dataclasses.dataclass(frozen=True)
class UpstreamResponse:
    status: int
    headers: Mapping[str, str]
    body: Any = None


class UpstreamError(Exception):
    """The request failed. ``sent`` says whether any byte of the request may
    have reached the upstream (the line between ``not_sent`` and
    ``may_have_applied`` for a write)."""

    def __init__(self, message: str, *, sent: bool) -> None:
        super().__init__(message)
        self.sent = sent


class Upstream(ABC):
    """The one place that touches a network. ``address`` is a resolved IP the
    broker already vetted: the adapter connects to it, not to the name."""

    @abstractmethod
    async def send(
        self, request: UpstreamRequest, address: str
    ) -> UpstreamResponse: ...


class Resolver(ABC):
    @abstractmethod
    async def resolve(self, host: str, port: Optional[int]) -> tuple[str, ...]: ...


# ---------- audit and outcomes ----------


class AuditSink(ABC):
    """Append-only record of what the broker did. ``intend`` is called BEFORE
    the request leaves and must raise if the record can not be kept (the broker
    then does not send); ``record`` is called after and never raises."""

    @abstractmethod
    async def intend(self, scope: Scope, actor: Actor, body: EventBody) -> None: ...

    @abstractmethod
    async def record(self, scope: Scope, actor: Actor, body: EventBody) -> None: ...


class OutcomeLedger(ABC):
    """Outcomes of writes by call id. A final outcome (applied, not_applied,
    not_sent) never changes; a late contradicting one is kept as history only."""

    @abstractmethod
    def record(
        self,
        call_id: str,
        request_hash: str,
        outcome: WriteOutcome,
        basis: str,
        evidence: str = "",
        pending: Optional[PendingWrite] = None,
    ) -> None: ...

    def claim(
        self, call_id: str, request_hash: str, pending: Optional[PendingWrite] = None
    ) -> Optional[str]:
        """Atomically record the call as in flight, or return the call id that
        blocks it (an unsettled identical write, or this very call already
        recorded). A durable ledger does this across processes."""
        blocker = self.blocking(request_hash)
        if blocker is None and self.outcome(call_id) is not None:
            blocker = call_id
        if blocker is None:
            self.record(
                call_id,
                request_hash,
                WriteOutcome.MAY_HAVE_APPLIED,
                "in_flight",
                pending=pending,
            )
        return blocker

    def unsettled(self, older_than_ms: Optional[int] = None) -> list[UnsettledWrite]:
        """Calls still ``accepted`` or ``may_have_applied`` (last changed at or
        before ``older_than_ms``), for the startup reconciliation."""
        return []

    @abstractmethod
    def blocking(self, request_hash: str) -> Optional[str]:
        """The call id of an unsettled identical write, else None."""

    @abstractmethod
    def outcome(self, call_id: str) -> Optional[WriteOutcome]: ...

    @abstractmethod
    def settle(self, call_id: str, verdict: Verdict, basis: str) -> None: ...


__all__ = [
    "ApprovalDesk",
    "AuditSink",
    "CredentialSpec",
    "DelegatedToken",
    "OboExchanger",
    "OutcomeLedger",
    "Principal",
    "Resolver",
    "SecretSource",
    "ToolApprovalStore",
    "Upstream",
    "UpstreamError",
    "UpstreamRequest",
    "UpstreamResponse",
]
