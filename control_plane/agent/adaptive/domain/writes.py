"""Write outcomes: what we know about a write after it was sent.

Five outcomes (ported from harness-next ``WriteOutcome``):

- ``not_sent``: refused or failed before anything left the host.
- ``accepted``: the system took it for later processing (202); not yet applied.
- ``applied``: confirmed done (a success reply, or proven by a read-back).
- ``not_applied``: the system definitely did not apply it (a clean refusal, or
  an absence the operation's author declared conclusive).
- ``may_have_applied``: uncertain (the connection broke after sending, a
  timeout, a 5xx). An uncertain write is NEVER retried; it is settled by a
  read-back, and an identical write is refused while it is unsettled.
"""

from __future__ import annotations

import dataclasses
import hashlib
from enum import StrEnum
from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.schema import canonical_json


class WriteOutcome(StrEnum):
    NOT_SENT = "not_sent"
    ACCEPTED = "accepted"
    APPLIED = "applied"
    NOT_APPLIED = "not_applied"
    MAY_HAVE_APPLIED = "may_have_applied"


#: Outcomes after which an identical write may be sent again.
SETTLED = frozenset({WriteOutcome.NOT_SENT, WriteOutcome.NOT_APPLIED})


@dataclasses.dataclass(frozen=True)
class PendingWrite:
    """What a restarted host needs to settle an unsettled write by read-back:
    who it ran as, which version, and the read-back the operation declared with
    only the body values its placeholders use (never a credential value)."""

    tenant: str
    user: str
    tool: str
    version_hash: str
    call_id: str
    connector: str
    credential: str
    idempotency_key: str
    run_id: str = ""
    principal: str = ""
    params: Mapping[str, str] = dataclasses.field(default_factory=dict)
    body_fields: Mapping[str, str] = dataclasses.field(default_factory=dict)
    readback: Optional[Mapping[str, Any]] = None  # Readback.to_dict()

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["params"] = dict(self.params)
        d["body_fields"] = dict(self.body_fields)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PendingWrite":
        return cls(
            **{f.name: d[f.name] for f in dataclasses.fields(cls) if f.name in d}
        )


@dataclasses.dataclass(frozen=True)
class UnsettledWrite:
    call_id: str
    request_hash: str
    outcome: WriteOutcome
    basis: str
    updated_ms: int
    pending: Optional[PendingWrite] = None


@dataclasses.dataclass(frozen=True)
class Verdict:
    outcome: WriteOutcome
    evidence: str = ""
    reads: int = 0


def classify_status(status: int) -> WriteOutcome:
    """The outcome of a write that got an HTTP reply."""
    if status == 202:
        return WriteOutcome.ACCEPTED
    if 200 <= status < 300:
        return WriteOutcome.APPLIED
    if status == 408 or status >= 500:
        return WriteOutcome.MAY_HAVE_APPLIED
    return WriteOutcome.NOT_APPLIED


def request_hash(
    host: str, method: str, path: str, query: Mapping[str, str], body: Any
) -> str:
    """Identity of a write request (what ``blocking`` compares)."""
    return hashlib.sha256(
        canonical_json(
            {
                "host": host,
                "method": method,
                "path": path,
                "query": dict(query),
                "body": body,
            }
        ).encode()
    ).hexdigest()


def idempotency_key(version_hash: str, call_id: str, payload_hash: str) -> str:
    """Derived by the host, never supplied by the tool: stable for one call
    (a re-delivery carries the same key), different for every other call."""
    digest = hashlib.sha256(
        f"idem-v1\n{version_hash}\n{call_id}\n{payload_hash}".encode()
    ).hexdigest()
    return digest[:40]


__all__ = [
    "PendingWrite",
    "UnsettledWrite",
    "SETTLED",
    "Verdict",
    "WriteOutcome",
    "classify_status",
    "idempotency_key",
    "request_hash",
]
