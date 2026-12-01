"""Typed event bodies and the envelope the log stamps around them.

Everything the harness does is an event. A body says what happened; the
*envelope* (``Envelope``) is stamped by the log from host context (tenant,
principal, run, actor, time, sequence, hash chain), never by the body, so a
body can not claim another tenant or user. Appends are idempotent by event id.

Only ``tool_version`` events change the catalog (``projection.fold``); the
rest are the audit/replay/learning record. Types defined now and wired in
phase 2 (approvals, write outcomes, model calls) fix the vocabulary early.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, ClassVar, Mapping, Optional

from control_plane.agent.adaptive.domain.errors import IntegrityError
from control_plane.agent.adaptive.domain.integrity import (
    PURPOSE_EVENT,
    KeyRing,
    event_mac_input,
)
from control_plane.agent.adaptive.domain.schema import canonical_json

ENVELOPE_VERSION = 1
GENESIS = "0" * 64


@dataclasses.dataclass(frozen=True)
class Actor:
    """Who acted (the agent, a worker it spawned, a learner), in which run."""

    agent: str = "adaptive"
    run_id: Optional[str] = None
    worker_chain: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "run_id": self.run_id,
            "worker_chain": list(self.worker_chain),
        }


@dataclasses.dataclass(frozen=True)
class EventBody:
    """Base of every body; subclasses set ``TYPE`` and use JSON-able fields."""

    TYPE: ClassVar[str] = ""

    def to_body(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class RunStarted(EventBody):
    TYPE: ClassVar[str] = "run_started"
    trigger: str = "user"
    #: The user's request (set only when learning captures run traces).
    request: str = ""


@dataclasses.dataclass(frozen=True)
class RunFinished(EventBody):
    """``reason``: done | step_limit | budget | cancelled | error | interrupted."""

    TYPE: ClassVar[str] = "run_finished"
    reason: str = "done"
    #: The final answer and the model rounds the turn took (learning traces).
    answer: str = ""
    rounds: int = 0


@dataclasses.dataclass(frozen=True)
class ModelCall(EventBody):
    TYPE: ClassVar[str] = "model_call"
    call_id: str = ""
    purpose: str = "agent"
    model: str = ""
    request_hash: str = ""


@dataclasses.dataclass(frozen=True)
class ToolVersionEvent(EventBody):
    """A version was written (``state == "draft"``, with ``content``) or moved
    to ``state``. The catalog is the fold of these."""

    TYPE: ClassVar[str] = "tool_version"
    tool: str = ""
    version: int = 0
    hash: str = ""
    state: str = ""
    by: str = ""
    base_hash: str = ""
    reason: str = ""
    content: Optional[dict] = None


@dataclasses.dataclass(frozen=True)
class ToolTested(EventBody):
    TYPE: ClassVar[str] = "tool_tested"
    tool: str = ""
    version: int = 0
    hash: str = ""
    passed: bool = False
    report: Optional[dict] = None


@dataclasses.dataclass(frozen=True)
class ToolPromotion(EventBody):
    """An admin decision to share a user's tool with the whole tenant. Recorded
    in the user's log (the decision) and the tenant's (the provenance of the
    copy); ``tenant_version`` is the number the copy got at tenant scope."""

    TYPE: ClassVar[str] = "tool_promotion"
    tool: str = ""
    version: int = 0
    hash: str = ""
    tenant_version: int = 0
    from_user: str = ""
    author: str = ""
    approver: str = ""
    role: str = ""
    reason: str = ""


@dataclasses.dataclass(frozen=True)
class ToolCall(EventBody):
    """Recorded BEFORE the call runs (fail closed: no record, no run)."""

    TYPE: ClassVar[str] = "tool_call"
    call_id: str = ""
    tool: str = ""
    version: int = 0
    hash: str = ""
    args_hash: str = ""
    op_class: str = "read"
    #: The model's arguments, capped (set only when learning captures traces).
    args: Optional[dict] = None


@dataclasses.dataclass(frozen=True)
class ToolResult(EventBody):
    TYPE: ClassVar[str] = "tool_result"
    call_id: str = ""
    ok: bool = True
    summary: str = ""
    error_kind: str = ""
    duration_ms: int = 0
    artifact: str = ""
    #: A capped copy of the output (set only when learning captures traces).
    output: str = ""
    #: Size of the result put in context, in characters (usage traces; 0 = unknown).
    chars: int = 0


@dataclasses.dataclass(frozen=True)
class ToolApproval(EventBody):
    TYPE: ClassVar[str] = "tool_approval"
    tool: str = ""
    hash: str = ""
    approver: str = ""
    role: str = ""
    proof: str = ""  # MAC (purpose "approval") of who approved which hash


@dataclasses.dataclass(frozen=True)
class IntegrityAnchor(EventBody):
    """Re-anchoring: a keyed event vouching for the unkeyed (legacy) events
    before it, by the sequence number and hash of the last of them."""

    TYPE: ClassVar[str] = "integrity_anchor"
    anchored_seq: int = 0
    anchored_hash: str = ""
    reason: str = ""
    by: str = ""


@dataclasses.dataclass(frozen=True)
class ApprovalRequested(EventBody):
    TYPE: ClassVar[str] = "approval_requested"
    approval_id: str = ""
    call_id: str = ""
    payload_hash: str = ""
    tool: str = ""


@dataclasses.dataclass(frozen=True)
class ApprovalResolved(EventBody):
    TYPE: ClassVar[str] = "approval_resolved"
    approval_id: str = ""
    payload_hash: str = ""
    decision: str = ""
    by: str = ""


@dataclasses.dataclass(frozen=True)
class AdaptiveApprovalRequest(EventBody):
    """A person is asked to approve one tool version (bound to ``hash``). This is
    the event a notification reads; it carries what the approver should see
    (hosts, credential NAME, capabilities), never a secret."""

    TYPE: ClassVar[str] = "adaptive_approval_request"
    approval_id: str = ""
    tool: str = ""
    version: int = 0
    hash: str = ""
    capabilities: tuple[str, ...] = ()
    roles: tuple[str, ...] = ()
    hosts: tuple[str, ...] = ()
    credential: str = ""
    author: str = ""
    expires_in_ms: int = 0


@dataclasses.dataclass(frozen=True)
class BrokerIntent(EventBody):
    """Recorded BEFORE a mediated request leaves the host (fail closed). Holds
    the request's shape, never a credential or a response."""

    TYPE: ClassVar[str] = "broker_intent"
    call_id: str = ""
    tool: str = ""
    hash: str = ""
    host: str = ""
    method: str = ""
    path: str = ""
    op: str = ""
    op_class: str = "read"
    request_hash: str = ""
    idempotency_key: str = ""
    principal: str = ""
    actor: str = ""


@dataclasses.dataclass(frozen=True)
class WriteOutcomeEvent(EventBody):
    """``outcome``: accepted | applied | may_have_applied | not_applied | not_sent."""

    TYPE: ClassVar[str] = "write_outcome"
    call_id: str = ""
    outcome: str = ""
    basis: str = ""
    evidence: str = ""


@dataclasses.dataclass(frozen=True)
class ErrorEvent(EventBody):
    TYPE: ClassVar[str] = "error"
    where: str = ""
    message: str = ""


EVENT_TYPES: dict[str, type[EventBody]] = {
    cls.TYPE: cls
    for cls in (
        RunStarted,
        RunFinished,
        ModelCall,
        ToolVersionEvent,
        ToolTested,
        ToolPromotion,
        ToolCall,
        ToolResult,
        ToolApproval,
        IntegrityAnchor,
        ApprovalRequested,
        ApprovalResolved,
        AdaptiveApprovalRequest,
        BrokerIntent,
        WriteOutcomeEvent,
        ErrorEvent,
    )
}


def register_event_type(cls: type[EventBody]) -> type[EventBody]:
    """Add an event type defined outside this module (a feature of the
    harness, e.g. learning). Idempotent; a different class under a taken
    ``TYPE`` is refused."""
    known = EVENT_TYPES.get(cls.TYPE)
    if known is not None and known is not cls:
        raise IntegrityError(f"event type {cls.TYPE!r} is already registered")
    if not cls.TYPE:
        raise IntegrityError("an event type needs a TYPE")
    EVENT_TYPES[cls.TYPE] = cls
    return cls


def body_from_dict(type_: str, body: Mapping[str, Any]) -> EventBody:
    cls = EVENT_TYPES.get(type_)
    if cls is None:
        raise IntegrityError(f"unknown event type {type_!r}")
    fields = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in body.items() if k in fields})


@dataclasses.dataclass(frozen=True)
class Event:
    """What a caller hands the log: an id (for idempotent appends) and a body."""

    id: str
    body: EventBody


_OPTIONAL = frozenset({"key_id", "mac"})  # absent in logs written before F-10


@dataclasses.dataclass(frozen=True)
class Envelope:
    """A stored event. ``body_json`` is the exact text the hash covers."""

    seq: int
    id: str
    ts_ms: int
    run_id: Optional[str]
    tenant: str
    principal: Optional[str]
    actor_json: str
    type: str
    body_json: str
    prev_hash: str
    hash: str
    v: int = ENVELOPE_VERSION
    key_id: str = ""
    mac: str = ""

    @property
    def body(self) -> EventBody:
        import json

        return body_from_dict(self.type, json.loads(self.body_json))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Envelope:
        try:
            fields = [
                f.name
                for f in dataclasses.fields(cls)
                if f.name not in _OPTIONAL or f.name in data
            ]
            return cls(**{name: data[name] for name in fields})
        except (KeyError, TypeError) as error:
            raise IntegrityError(f"stored event is malformed: {error}") from error


def _digest(prev_hash: str, parts: Mapping[str, Any]) -> str:
    text = prev_hash + "\n" + canonical_json(parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seal(
    *,
    seq: int,
    event: Event,
    ts_ms: int,
    tenant: str,
    principal: Optional[str],
    actor: Actor,
    prev_hash: str,
    keys: Optional[KeyRing] = None,
) -> Envelope:
    """Stamp ``event`` with host context and chain it to ``prev_hash``; with
    ``keys`` the event is also sealed with the ring's current key."""
    body_json = canonical_json(event.body.to_body())
    actor_json = canonical_json(actor.to_dict())
    parts = _hash_parts(
        event.id,
        ts_ms,
        actor.run_id,
        tenant,
        principal,
        actor_json,
        event.body.TYPE,
        body_json,
    )
    chain_hash = _digest(prev_hash, parts)
    key_id = mac = ""
    if keys is not None:
        key_id = keys.current_key_id()
        mac = keys.sign(
            key_id,
            PURPOSE_EVENT,
            event_mac_input(seq, key_id, chain_hash, ENVELOPE_VERSION),
        )
    return Envelope(
        seq=seq,
        id=event.id,
        ts_ms=ts_ms,
        run_id=actor.run_id,
        tenant=tenant,
        principal=principal,
        actor_json=actor_json,
        type=event.body.TYPE,
        body_json=body_json,
        prev_hash=prev_hash,
        hash=chain_hash,
        key_id=key_id,
        mac=mac,
    )


def _hash_parts(id_, ts_ms, run_id, tenant, principal, actor_json, type_, body_json):
    return {
        "id": id_,
        "ts": ts_ms,
        "run": run_id,
        "tenant": tenant,
        "principal": principal,
        "actor": actor_json,
        "type": type_,
        "body": body_json,
    }


def _check_mac(env: Envelope, keys: Optional[KeyRing]) -> None:
    if keys is None:
        raise IntegrityError(
            f"event {env.seq} is sealed with key {env.key_id!r} but no key ring "
            "is configured",
            hint="configure the integrity key ring the log was written with",
        )
    data = event_mac_input(env.seq, env.key_id, env.hash, env.v)
    if not (
        env.key_id and env.mac and keys.verify(env.key_id, PURPOSE_EVENT, data, env.mac)
    ):
        raise IntegrityError(
            f"event {env.seq} fails its integrity seal",
            hint="the stored event was forged or edited, or its key is unknown "
            "or retired; it is refused",
        )


def verify_link(env: Envelope, keys: Optional[KeyRing] = None) -> None:
    """Raise ``IntegrityError`` unless ``env``'s hash matches its own content and
    its ``prev_hash`` (one link; ``verify_chain`` checks all of them in order).
    With ``keys`` an unkeyed event is refused too; a keyed one needs its MAC."""
    parts = _hash_parts(
        env.id,
        env.ts_ms,
        env.run_id,
        env.tenant,
        env.principal,
        env.actor_json,
        env.type,
        env.body_json,
    )
    if env.hash != _digest(env.prev_hash, parts):
        raise IntegrityError(
            f"event {env.seq} does not match its hash",
            hint="the stored event was edited; it is refused",
        )
    if env.key_id or env.mac or keys is not None:
        if not (env.key_id or env.mac):
            raise IntegrityError(
                f"event {env.seq} is not sealed",
                hint="an unkeyed event can not be vouched for here; it is refused",
            )
        _check_mac(env, keys)


def verify_chain(
    envelopes: list[Envelope],
    keys: Optional[KeyRing] = None,
    *,
    allow_legacy_tail: bool = False,
    start: int = 0,
) -> None:
    """Raise ``IntegrityError`` unless ``envelopes`` are one unbroken chain
    from genesis with consecutive sequence numbers.

    With ``keys``: every event after the first keyed one must be keyed and
    verify; unkeyed (legacy) events must be followed by a keyed
    ``integrity_anchor`` naming the last of them. ``allow_legacy_tail`` accepts
    an unanchored legacy tail (only the re-anchoring itself uses it). Without
    ``keys`` a keyed log is refused: a missing key ring never downgrades.

    ``start`` skips the first ``start`` envelopes (already verified by this
    caller) and checks the rest against the last skipped one: the sealing state
    at that point follows from that envelope alone (a sealed one means sealed
    from here on and nothing pending; an unsealed one under ``keys`` means an
    anchor is still owed)."""
    prev = envelopes[start - 1].hash if start else GENESIS
    keyed_seen = False
    legacy_pending = False
    if start:
        last = envelopes[start - 1]
        sealed = bool(last.key_id or last.mac)
        keyed_seen = sealed
        legacy_pending = keys is not None and not sealed
    for index, env in enumerate(envelopes[start:], start=start + 1):
        parts = _hash_parts(
            env.id,
            env.ts_ms,
            env.run_id,
            env.tenant,
            env.principal,
            env.actor_json,
            env.type,
            env.body_json,
        )
        if (
            env.seq != index
            or env.prev_hash != prev
            or env.hash != _digest(prev, parts)
        ):
            raise IntegrityError(
                f"event log is broken at position {index}",
                hint="the stored log was edited or truncated; it is refused",
            )
        if env.key_id or env.mac:
            _check_mac(env, keys)
            if legacy_pending:
                anchor = (
                    json.loads(env.body_json) if env.type == "integrity_anchor" else {}
                )
                if (
                    anchor.get("anchored_seq") != index - 1
                    or anchor.get("anchored_hash") != prev
                ):
                    raise IntegrityError(
                        f"event {index} follows unsealed events without anchoring them",
                        hint="unsealed events can only be vouched for by an "
                        "integrity_anchor event; the log is refused",
                    )
                legacy_pending = False
            keyed_seen = True
        elif keys is not None:
            if keyed_seen:
                raise IntegrityError(
                    f"event {index} is unsealed in a sealed log",
                    hint="an event without a seal after sealed ones is a "
                    "forgery or a downgrade; the log is refused",
                )
            legacy_pending = True
        prev = env.hash
    if legacy_pending and not allow_legacy_tail:
        raise IntegrityError(
            "the log predates integrity keys and was not re-anchored",
            hint="an operator must run the re-anchoring (migrate_store --reanchor)",
        )


__all__ = [
    "ENVELOPE_VERSION",
    "GENESIS",
    "IntegrityAnchor",
    "Actor",
    "AdaptiveApprovalRequest",
    "ApprovalRequested",
    "BrokerIntent",
    "ApprovalResolved",
    "Envelope",
    "ErrorEvent",
    "Event",
    "EventBody",
    "ModelCall",
    "RunFinished",
    "RunStarted",
    "ToolApproval",
    "ToolCall",
    "ToolPromotion",
    "ToolResult",
    "ToolTested",
    "ToolVersionEvent",
    "WriteOutcomeEvent",
    "body_from_dict",
    "register_event_type",
    "seal",
    "verify_chain",
    "verify_link",
]
