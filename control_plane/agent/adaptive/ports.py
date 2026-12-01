"""The ports of the adaptive harness (ABCs; the domain and adapters meet here).

Nothing here knows LangChain, LangGraph, FastAPI or a database. Every port is
injectable so the whole loop runs deterministically in tests: ``Clock``,
``IdGen``, ``ToolStore`` (the event log and its catalog fold), ``ToolExecutor``,
``Gate``, ``Approver`` and ``ApprovalStore``, ``ArtifactStore``,
``CredentialBroker`` (phase 2 seam), ``Scrubber`` and ``Meter``.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.errors import NotPermitted
from control_plane.agent.adaptive.domain.events import Actor, Envelope, Event
from control_plane.agent.adaptive.domain.integrity import KeyRing
from control_plane.agent.adaptive.domain.promotion import (
    PromotionDecision,
    PromotionResult,
)
from control_plane.agent.adaptive.domain.report import (
    ExecutionResult,
    GateReport,
    Limits,
)
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolRecord, ToolVersion


class Clock(ABC):
    """Two clocks: wall time stamps events; the monotonic one is the only
    source for expiry (a wall clock stepping back must not revive anything)."""

    @abstractmethod
    def now_ms(self) -> int: ...

    @abstractmethod
    def monotonic_ms(self) -> int: ...


class IdGen(ABC):
    @abstractmethod
    def new_id(self) -> str: ...


# ---------- store: the event log and its catalog ----------


@dataclasses.dataclass(frozen=True)
class Snapshot:
    """The catalog of one scope: records by name and its ``catalog_version``
    (the count of ``tool_version`` events; it only moves when the catalog does)."""

    records: Mapping[str, ToolRecord]
    catalog_version: int


class ToolStore(ABC):
    """An append-only, hash-chained event log per scope, and its fold.

    Adapters keep tenant and user in every key. ``append`` stamps each event
    with the host's context (never the body's), skips an id it already holds
    without consuming a sequence number, and refuses with ``ConcurrencyConflict``
    when ``expected_catalog_version`` is set and the catalog moved since.

    ``keys`` is the integrity key ring the log is sealed with (None: unkeyed,
    legacy mode); the approval ledger uses it to check each approval's proof.
    """

    keys: Optional[KeyRing] = None

    @abstractmethod
    async def load(self, scope: Scope) -> Snapshot: ...

    @abstractmethod
    async def append(
        self,
        scope: Scope,
        events: Sequence[Event],
        *,
        actor: Actor,
        expected_catalog_version: Optional[int] = None,
    ) -> list[Envelope]: ...

    @abstractmethod
    async def read_log(self, scope: Scope, after_seq: int = 0) -> list[Envelope]: ...

    async def promote(
        self,
        scope: Scope,
        tool: str,
        version_hash: str,
        decision: PromotionDecision,
        *,
        promotion_id: str,
        actor: Actor,
    ) -> PromotionResult:
        """Share a user's active tool with the tenant on an admin's decision.

        The decision is checked (admin role, not the agent, not the author), the
        copy and the decision are recorded as events (the user's log holds the
        decision, the tenant's the copy and its provenance), atomically where
        the store can. Idempotent by ``promotion_id``. Not every store supports
        it: the default refuses.
        """
        raise NotPermitted(
            "this tool store cannot promote tools to the tenant",
            hint="use a log-backed store (memory, file or db)",
        )


# ---------- running and gating ----------


class ToolExecutor(ABC):
    """Runs one version's code on JSON in, JSON out. Never raises for a failed
    run: the failure is in the result."""

    @abstractmethod
    async def execute(
        self,
        version: ToolVersion,
        args: Mapping[str, Any],
        ctx: Mapping[str, Any],
        limits: Limits,
    ) -> ExecutionResult: ...


class Gate(ABC):
    """Decides whether a version may serve. Fail closed."""

    @abstractmethod
    async def evaluate(self, version: ToolVersion) -> GateReport: ...


# ---------- approvals (phase 2 wiring; phase 1 refuses risky capabilities) ----------


@dataclasses.dataclass(frozen=True)
class ApprovalRequest:
    """Bound to a content hash: approving it approves exactly this version."""

    scope: Scope
    tool: str
    version_hash: str
    capabilities: tuple[str, ...]
    approval_id: str = ""


@dataclasses.dataclass(frozen=True)
class Approval:
    """``pending``: not approved yet, but a person can still approve (the gate
    then parks the version in ``pending_approval`` instead of rejecting it)."""

    approved: bool
    approver: str = ""
    reason: str = ""
    pending: bool = False


class Approver(ABC):
    @abstractmethod
    async def decide(self, request: ApprovalRequest) -> Approval: ...


@dataclasses.dataclass(frozen=True)
class Claimed:
    """A one-shot claim: the stored arguments that must run, nothing else."""

    ok: bool
    approval_id: str = ""
    args: Optional[Mapping[str, Any]] = None
    reason: str = ""


class ApprovalStore(ABC):
    """Approvals for individual calls: one per call id, bound to the payload
    hash, claimed once before execution, expiring on the monotonic clock."""

    @abstractmethod
    async def request(
        self, call_id: str, tool: str, args: Mapping[str, Any]
    ) -> str: ...

    @abstractmethod
    async def resolve(self, approval_id: str, approved: bool, by: str) -> None: ...

    @abstractmethod
    async def claim(self, approval_id: str, expected_payload_hash: str) -> Claimed: ...


# ---------- artifacts, secrets, metering ----------


@dataclasses.dataclass(frozen=True)
class ArtifactRef:
    sha256: str
    size: int

    def __str__(self) -> str:
        return f"artifact:{self.sha256[:12]} ({self.size} chars)"


class ArtifactStore(ABC):
    """Content-addressed text blobs (oversize results are kept here)."""

    @abstractmethod
    async def put(self, text: str) -> ArtifactRef: ...

    @abstractmethod
    async def get(self, ref: ArtifactRef) -> str: ...

    async def find(self, prefix: str) -> ArtifactRef:
        """The ref whose digest starts with ``prefix`` (``KeyError`` if none
        or ambiguous). Stores that cannot look up by prefix keep this default."""
        raise KeyError(prefix)


@dataclasses.dataclass(frozen=True)
class BrokerRequest:
    """One request for the broker to make. ``connector`` is the host (already
    checked against the tool's approved declaration); ``credential`` is a NAME."""

    connector: str
    method: str
    path: str
    body: Any = None
    query: Mapping[str, str] = dataclasses.field(default_factory=dict)
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    credential: str = ""
    write: bool = False
    op: str = ""


@dataclasses.dataclass(frozen=True)
class BrokerResponse:
    """``status`` 0: the broker did not get a reply. ``sent`` says whether the
    request may have left (False: it certainly did not). ``error`` is a stable
    code (``not_allowed``, ``rate_limited``, ``lost``, ...)."""

    status: int
    body: Any = None
    sent: bool = True
    error: str = ""


@dataclasses.dataclass(frozen=True)
class CallContext:
    """Who and what a call is for. ``principal`` and ``actor`` are set by the
    host on every call (never by the model); ``call_id`` ties the audit trail
    to the ``tool_call`` event."""

    scope: Scope
    run_id: Optional[str] = None
    approval_id: Optional[str] = None
    idempotency_key: Optional[str] = None
    principal: Optional[str] = None
    actor: Optional[Actor] = None
    call_id: str = ""
    tool: str = ""
    version_hash: str = ""
    op_class: str = "read"


class CredentialBroker(ABC):
    """The only holder of secrets (phase 2). A tool never sees a credential:
    it asks, the broker adds it, scrubs the reply and records the intent first."""

    @abstractmethod
    async def call(
        self, request: BrokerRequest, ctx: CallContext
    ) -> BrokerResponse: ...


class Scrubber(ABC):
    """Removes secrets from text before it reaches the model or an event."""

    @abstractmethod
    def scrub(self, text: str) -> str: ...


class Meter(ABC):
    """Counts and times (tool calls, gate runs, sizes); a no-op by default."""

    @abstractmethod
    def record(self, name: str, value: float, **tags: str) -> None: ...


__all__ = [
    "Approval",
    "ApprovalRequest",
    "ApprovalStore",
    "Approver",
    "ArtifactRef",
    "ArtifactStore",
    "BrokerRequest",
    "BrokerResponse",
    "CallContext",
    "Clock",
    "CredentialBroker",
    "Gate",
    "IdGen",
    "Meter",
    "Claimed",
    "Scrubber",
    "Snapshot",
    "ToolExecutor",
    "ToolStore",
]
