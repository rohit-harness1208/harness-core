"""Pure rules of the durable trust state: hash-chained streams for approvals and
write calls, their folds, and the one transition rule a store enforces.

Both stores keep an append-only stream per key (an approval id, a call id). An
entry is ``(seq, ts_ms, kind, body_json, prev_hash, hash)``; the hash covers the
stream key, the position and the exact body text, and chains to the previous
entry. The folded row a store keeps for queries is derived data: the stream is
the truth, so a corrupted or lost fold row is rebuilt, a broken stream refuses.

``next_approval_step`` is the single-use / compare-and-swap rule: given what is
stored and the record a caller wants stored, it returns the one entry that
moves the stored state to the new one, or raises ``ApprovalConflict``. Two
admins racing on one approval both ask for a step from the same base; the
store applies the first and the second no longer matches (it is refused, then
re-reads and sees the settled record).
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.approvals import (
    ApprovalRecord,
    ApprovalState,
)
from control_plane.agent.adaptive.domain.errors import (
    ApprovalConflict,
    IntegrityError,
)
from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.adaptive.domain.writes import WriteOutcome

GENESIS = "0" * 64

# approval stream kinds
OPENED = "opened"
APPROVED = "approved"
DENIED = "denied"
EXPIRED = "expired"
CANCELLED = "cancelled"
_TERMINAL_KIND = {
    ApprovalState.DENIED: DENIED,
    ApprovalState.EXPIRED: EXPIRED,
    ApprovalState.CANCELLED: CANCELLED,
}


@dataclasses.dataclass(frozen=True)
class StreamEntry:
    seq: int
    ts_ms: int
    kind: str
    body_json: str
    prev_hash: str
    hash: str


def link_hash(
    stream: str, seq: int, ts_ms: int, kind: str, body_json: str, prev_hash: str
) -> str:
    text = canonical_json(
        {
            "stream": stream,
            "seq": seq,
            "ts": ts_ms,
            "kind": kind,
            "body": body_json,
            "prev": prev_hash,
        }
    )
    return hashlib.sha256(text.encode()).hexdigest()


def seal_entry(
    stream: str,
    seq: int,
    ts_ms: int,
    kind: str,
    body: Mapping[str, Any],
    prev_hash: str,
) -> StreamEntry:
    body_json = canonical_json(body)
    return StreamEntry(
        seq,
        ts_ms,
        kind,
        body_json,
        prev_hash,
        link_hash(stream, seq, ts_ms, kind, body_json, prev_hash),
    )


def verify_stream(stream: str, entries: Sequence[StreamEntry]) -> None:
    """Raise ``IntegrityError`` unless ``entries`` are one unbroken chain from
    genesis with consecutive sequence numbers."""
    prev = GENESIS
    for index, e in enumerate(entries, start=1):
        if (
            e.seq != index
            or e.prev_hash != prev
            or e.hash
            != link_hash(stream, e.seq, e.ts_ms, e.kind, e.body_json, e.prev_hash)
        ):
            raise IntegrityError(
                f"the stream {stream!r} is broken at entry {index}",
                hint="the stored history was edited; it is refused",
            )
        prev = e.hash


# ---------- approvals ----------


def record_to_dict(r: ApprovalRecord) -> dict[str, Any]:
    return {
        "approval_id": r.approval_id,
        "tenant": r.tenant,
        "author": r.author,
        "tool": r.tool,
        "version": r.version,
        "hash": r.hash,
        "capabilities": list(r.capabilities),
        "hosts": list(r.hosts),
        "credential": r.credential,
        "roles": list(r.roles),
        "expires_at_ms": r.expires_at_ms,
        "created_ms": r.created_ms,
        "run_id": r.run_id,
        "state": r.state.value,
        "approvals": [[role, who] for role, who in r.approvals],
    }


def record_from_dict(d: Mapping[str, Any]) -> ApprovalRecord:
    return ApprovalRecord(
        approval_id=d["approval_id"],
        tenant=d["tenant"],
        author=d["author"],
        tool=d["tool"],
        version=d["version"],
        hash=d["hash"],
        capabilities=tuple(d["capabilities"]),
        hosts=tuple(d["hosts"]),
        credential=d["credential"],
        roles=tuple(d["roles"]),
        expires_at_ms=d["expires_at_ms"],
        created_ms=d["created_ms"],
        run_id=d.get("run_id", ""),
        state=ApprovalState(d["state"]),
        approvals=tuple((role, who) for role, who in d.get("approvals", ())),
    )


def fold_approval(
    approval_id: str, entries: Sequence[tuple[str, Mapping[str, Any]]]
) -> ApprovalRecord:
    """The record a stream of ``(kind, body)`` entries says (first is ``opened``)."""
    if not entries or entries[0][0] != OPENED:
        raise IntegrityError(f"approval stream {approval_id!r} does not start opened")
    record = record_from_dict(entries[0][1]["record"])
    if record.approval_id != approval_id:
        raise IntegrityError(f"approval stream {approval_id!r} holds another record")
    for kind, body in entries[1:]:
        if kind == APPROVED:
            approvals = (*record.approvals, (body["role"], body["by"]))
            done = len(approvals) == len(record.roles)
            record = dataclasses.replace(
                record,
                approvals=approvals,
                state=ApprovalState.APPROVED if done else ApprovalState.PENDING,
            )
        elif kind == DENIED:
            record = dataclasses.replace(record, state=ApprovalState.DENIED)
        elif kind == EXPIRED:
            record = dataclasses.replace(record, state=ApprovalState.EXPIRED)
        elif kind == CANCELLED:
            record = dataclasses.replace(record, state=ApprovalState.CANCELLED)
        else:
            raise IntegrityError(f"unknown approval entry {kind!r}")
    return record


def next_approval_step(
    stored: Optional[ApprovalRecord], new: ApprovalRecord, by: str = ""
) -> tuple[str, dict[str, Any]]:
    """The entry that takes ``stored`` to ``new``. Raises ``ApprovalConflict``
    when ``stored`` is not the state ``new`` was derived from (including when it
    already equals ``new``: that writer lost the race)."""
    if stored is None:
        return OPENED, {"record": record_to_dict(new)}
    # No "same record again" shortcut: two writers that both derived the same
    # next state from the same base (one admin approving twice, two denies)
    # produce equal records, and only one of them may win.
    if not stored.pending:
        raise ApprovalConflict(
            f"approval {stored.approval_id} is already {stored.state.value}",
            hint="an approval resolves once; the agent must ask for a new one",
        )
    same_base = (
        new.approval_id == stored.approval_id
        and new.hash == stored.hash
        and new.tenant == stored.tenant
        and new.roles == stored.roles
    )
    if same_base and new.approvals == stored.approvals:
        kind = _TERMINAL_KIND.get(new.state)
        if kind is not None:
            return kind, {"by": by}
    if (
        same_base
        and new.approvals[:-1] == stored.approvals
        and len(new.approvals) == len(stored.approvals) + 1
        and new.state in (ApprovalState.PENDING, ApprovalState.APPROVED)
    ):
        role, who = new.approvals[-1]
        return APPROVED, {"role": role, "by": who}
    raise ApprovalConflict(
        f"approval {stored.approval_id} changed while it was being resolved",
        hint="read it again; another approver may have acted",
    )


# ---------- write calls ----------

UNSETTLED = frozenset({WriteOutcome.ACCEPTED, WriteOutcome.MAY_HAVE_APPLIED})
FINAL = frozenset(
    {WriteOutcome.APPLIED, WriteOutcome.NOT_APPLIED, WriteOutcome.NOT_SENT}
)

OUTCOME = "outcome"
CONFLICT = "conflict"


@dataclasses.dataclass(frozen=True)
class WriteState:
    request_hash: str
    outcome: WriteOutcome
    basis: str
    evidence: str
    pending: Optional[dict[str, Any]]


def fold_write(
    call_id: str, entries: Sequence[tuple[str, Mapping[str, Any]]]
) -> WriteState:
    """The state of a call: the last ``outcome`` entry, keeping the first
    one's pending context. ``conflict`` entries (a late, contradicting
    settlement) are history only."""
    state: Optional[WriteState] = None
    for kind, body in entries:
        if kind == CONFLICT:
            continue
        if kind != OUTCOME:
            raise IntegrityError(f"unknown write entry {kind!r} in {call_id!r}")
        pending = body.get("pending") or (state.pending if state else None)
        state = WriteState(
            body["request_hash"],
            WriteOutcome(body["outcome"]),
            body.get("basis", ""),
            body.get("evidence", ""),
            pending,
        )
    if state is None:
        raise IntegrityError(f"write stream {call_id!r} has no outcome")
    return state


__all__ = [
    "CONFLICT",
    "OUTCOME",
    "WriteState",
    "fold_write",
    "APPROVED",
    "CANCELLED",
    "DENIED",
    "EXPIRED",
    "FINAL",
    "GENESIS",
    "OPENED",
    "StreamEntry",
    "UNSETTLED",
    "fold_approval",
    "link_hash",
    "next_approval_step",
    "record_from_dict",
    "record_to_dict",
    "seal_entry",
    "verify_stream",
]
