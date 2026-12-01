"""Registry state as an incremental fold over the scope's event log (pure).

One pass feeds two things: governance (ownership, pins, rejections, archives,
evals, experiments) from the registry events, and usage traces (calls, success,
latency, size, last used, per version hash) from the tool and skill events the
harness already records. ``feed`` takes envelopes in order and can be called
again with the next ones, so a reader keeps a cursor instead of re-reading.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Iterable

from control_plane.agent.adaptive.domain.events import (
    Envelope,
    ToolCall,
    ToolResult,
    ToolVersionEvent,
)
from control_plane.agent.adaptive.registry.domain.events import (
    RegistryDecisionEvent,
    RegistryEvalEvent,
    RegistryExperimentEvent,
    RegistryMetaEvent,
)

Key = tuple[str, str]  # (kind, name)
MAX_SAMPLES = 500


@dataclasses.dataclass
class Arm:
    """Usage of one content hash (one version of one entry)."""

    n: int = 0
    ok: int = 0
    ms: list[int] = dataclasses.field(default_factory=list)
    chars: int = 0

    def add(self, ok: bool, ms: int = 0, chars: int = 0) -> None:
        self.n += 1
        self.ok += 1 if ok else 0
        self.ms.append(ms)
        if len(self.ms) > MAX_SAMPLES:
            del self.ms[: len(self.ms) - MAX_SAMPLES]
        self.chars += chars

    @property
    def success(self) -> float:
        return self.ok / self.n if self.n else 0.0


@dataclasses.dataclass
class Usage:
    """Everything the log says about one entry's use."""

    calls: int = 0
    ok: int = 0
    errors: dict[str, int] = dataclasses.field(default_factory=dict)
    ms: list[int] = dataclasses.field(default_factory=list)
    chars: int = 0
    first_ms: int = 0
    last_ms: int = 0
    arms: dict[str, Arm] = dataclasses.field(default_factory=dict)

    @property
    def success(self) -> float:
        return self.ok / self.calls if self.calls else 0.0


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


class RegistryFold:
    def __init__(self) -> None:
        self.seq = 0
        self.meta: dict[Key, RegistryMetaEvent] = {}
        self.pinned: dict[Key, str] = {}
        self.rejected: dict[Key, set[str]] = {}
        self.archived: set[Key] = set()
        self.evals: dict[Key, RegistryEvalEvent] = {}
        self.experiments: dict[str, RegistryExperimentEvent] = {}
        self.usage: dict[Key, Usage] = {}
        #: who wrote each tool version (by its content hash)
        self.author_of: dict[str, str] = {}
        self._open: dict[str, tuple[str, str, int]] = {}  # call_id -> (tool, hash, ts)

    # ---------- feeding ----------

    def feed(self, envelopes: Iterable[Envelope]) -> RegistryFold:
        for env in envelopes:
            self.seq = max(self.seq, env.seq)
            handler = _HANDLERS.get(env.type)
            if handler is not None:
                handler(self, env, env.body)
        return self

    def _use(self, kind: str, name: str, ts: int) -> Usage:
        use = self.usage.setdefault((kind, name), Usage())
        if not use.first_ms:
            use.first_ms = ts
        use.last_ms = max(use.last_ms, ts)
        return use

    def _meta(self, env: Envelope, body: RegistryMetaEvent) -> None:
        self.meta[(body.kind, body.name)] = body

    def _decision(self, env: Envelope, body: RegistryDecisionEvent) -> None:
        key = (body.kind, body.name)
        if body.decision in ("enable", "approve"):
            self.pinned[key] = body.hash
            self.rejected.get(key, set()).discard(body.hash)
        elif body.decision == "disable":
            self.pinned.pop(key, None)
        elif body.decision == "reject":
            self.rejected.setdefault(key, set()).add(body.hash)
        elif body.decision == "archive":
            self.archived.add(key)
        elif body.decision == "restore":
            self.archived.discard(key)

    def _eval(self, env: Envelope, body: RegistryEvalEvent) -> None:
        self.evals[(body.kind, body.name)] = body

    def _experiment(self, env: Envelope, body: RegistryExperimentEvent) -> None:
        known = self.experiments.get(body.experiment)
        if known is not None and body.state == "started":
            return  # a duplicate start never rewrites an experiment
        if known is not None:  # keep the definition, take the new state
            body = dataclasses.replace(
                known,
                state=body.state,
                winner=body.winner or known.winner,
                reason=body.reason,
            )
        self.experiments[body.experiment] = body

    def _version(self, env: Envelope, body: ToolVersionEvent) -> None:
        if body.content is not None:
            self.author_of[body.hash] = body.by

    def _call(self, env: Envelope, body: ToolCall) -> None:
        self._open[body.call_id] = (body.tool, body.hash, env.ts_ms)

    def _result(self, env: Envelope, body: ToolResult) -> None:
        opened = self._open.pop(body.call_id, None)
        if opened is None:
            return
        tool, version_hash, ts = opened
        use = self._use("tool", tool, env.ts_ms)
        use.calls += 1
        use.ok += 1 if body.ok else 0
        if not body.ok:
            kind = body.error_kind or "error"
            use.errors[kind] = use.errors.get(kind, 0) + 1
        use.ms.append(body.duration_ms)
        if len(use.ms) > MAX_SAMPLES:
            del use.ms[: len(use.ms) - MAX_SAMPLES]
        chars = int(getattr(body, "chars", 0) or len(body.output))
        use.chars += chars
        if version_hash:
            use.arms.setdefault(version_hash, Arm()).add(
                body.ok, body.duration_ms, chars
            )

    def _skill_loaded(self, env: Envelope, body: Any) -> None:
        use = self._use("skill", body.skill, env.ts_ms)
        use.calls += 1

    def _skill_outcome(self, env: Envelope, body: Any) -> None:
        use = self._use("skill", body.skill, env.ts_ms)
        use.ok += 1 if body.helpful else 0
        if not body.helpful:
            use.errors["harmful"] = use.errors.get("harmful", 0) + 1
        use.arms.setdefault(body.hash, Arm()).add(bool(body.helpful))


_HANDLERS: dict[str, Any] = {
    RegistryMetaEvent.TYPE: RegistryFold._meta,
    RegistryDecisionEvent.TYPE: RegistryFold._decision,
    RegistryEvalEvent.TYPE: RegistryFold._eval,
    RegistryExperimentEvent.TYPE: RegistryFold._experiment,
    ToolVersionEvent.TYPE: RegistryFold._version,
    ToolCall.TYPE: RegistryFold._call,
    ToolResult.TYPE: RegistryFold._result,
    "skill_loaded": RegistryFold._skill_loaded,
    "skill_outcome": RegistryFold._skill_outcome,
}

__all__ = ["Arm", "Key", "RegistryFold", "Usage", "merge_folds", "percentile"]


def merge_folds(tenant: RegistryFold, user: RegistryFold) -> RegistryFold:
    """One read view over both scopes; the user's entries win (as their tools
    shadow the tenant's). Used by reports, never by the write path."""
    merged = RegistryFold()
    merged.seq = user.seq
    for source in (tenant, user):
        merged.meta.update(source.meta)
        merged.pinned.update(source.pinned)
        for key, hashes in source.rejected.items():
            merged.rejected.setdefault(key, set()).update(hashes)
        merged.archived |= source.archived
        merged.evals.update(source.evals)
        merged.experiments.update(source.experiments)
        merged.usage.update(source.usage)
        merged.author_of.update(source.author_of)
    return merged
