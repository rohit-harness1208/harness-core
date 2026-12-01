"""Deterministic replay of the event log through the fold.

The catalog is a pure fold of the scope's log (D1), so replaying the events
must reproduce the tool state exactly: the same versions, hashes, statuses,
reasons and activation order, at every point in time. ``state_digest`` is the
canonical fingerprint; ``verify_replay`` checks it three ways:

1. the chain verifies (the log was not edited or truncated);
2. folding the whole log gives the state the store serves;
3. at every ``state_checkpoint`` the runtime wrote at the end of a run, the
   fold of the log up to that point has the digest the runtime saw then.

(In harness-next, log-only replay could not reproduce model requests; tool
state is what the log alone CAN reproduce exactly, so that is what is checked.)
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.errors import IntegrityError
from control_plane.agent.adaptive.domain.events import Envelope, verify_chain
from control_plane.agent.adaptive.domain.projection import fold
from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolRecord
from control_plane.agent.adaptive.learning.domain.events import StateCheckpointEvent


def state_digest(records: Mapping[str, ToolRecord], catalog_version: int = 0) -> str:
    """A canonical fingerprint of a catalog: names sorted, every version's
    hash, status and reason, and the activation order."""
    parts = {
        name: {
            "versions": [
                [e.version.number, e.version.hash, e.status.value, e.reason]
                for e in record.entries
            ],
            "activations": list(record.activations),
        }
        for name, record in sorted(records.items())
    }
    text = canonical_json({"catalog_version": catalog_version, "tools": parts})
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def state_at(
    scope: Scope, envelopes: Sequence[Envelope], seq: Optional[int] = None
) -> tuple[Mapping[str, ToolRecord], int]:
    """The catalog as of ``seq`` (the whole log when None)."""
    upto = [e for e in envelopes if seq is None or e.seq <= seq]
    return fold(scope, upto)


@dataclasses.dataclass(frozen=True)
class ReplayVerdict:
    ok: bool
    events: int
    checkpoints: int
    problems: tuple[str, ...] = ()
    digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


async def verify_replay(store: Any, scope: Scope) -> ReplayVerdict:
    """Replay ``scope``'s log and compare with what is served and with every
    recorded checkpoint. Never raises for a mismatch: it reports."""
    problems: list[str] = []
    try:
        envelopes = await store.read_log(scope)
        verify_chain(envelopes, getattr(store, "keys", None))
        served = await store.load(scope)
    except IntegrityError as error:  # the store verifies the chain on every read
        return ReplayVerdict(False, 0, 0, (f"chain: {error.message}",))
    served_digest = state_digest(served.records, served.catalog_version)
    records, version = fold(scope, envelopes)
    replayed = state_digest(records, version)
    if replayed != served_digest:
        problems.append("the replayed state differs from the state the store serves")
    checkpoints = 0
    for env in envelopes:
        if env.type != StateCheckpointEvent.TYPE:
            continue
        body = env.body
        assert isinstance(body, StateCheckpointEvent)
        checkpoints += 1
        before = [e for e in envelopes if e.seq < env.seq]
        recs, ver = fold(scope, before)
        if ver != body.catalog_version or state_digest(recs, ver) != body.digest:
            problems.append(
                f"checkpoint at seq {env.seq}: replay does not reproduce the state "
                "the runtime recorded"
            )
    return ReplayVerdict(
        not problems, len(envelopes), checkpoints, tuple(problems), replayed
    )


__all__ = ["ReplayVerdict", "state_at", "state_digest", "verify_replay"]
