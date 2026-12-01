"""Which tools the model is bound to this round: governance, A/B arm, working set.

``RegistryView`` keeps one folded ``RegistryFold`` per scope and advances it
with ``read_log(after_seq)`` (with an ``incremental`` store that verifies only
the new tail). ``RegistryPolicy`` is made per turn and implements the
``ExposurePolicy`` the toolbelt calls each round:

1. governance (``domain.govern``): hidden until enabled, a changed description
   serves the approved version until the diff is approved, rejected hashes never;
2. A/B: when an experiment is running for a tool, this run's arm picks the version;
3. working set: with ``on_demand`` and a catalog at least ``bind_all_below``
   large, bind only pinned + recently used + what this turn loaded, in an
   append-only order (the prompt prefix before a newly loaded tool is
   byte-identical, so the cache keeps hitting); else bind everything sorted.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolRecord, ToolState, ToolVersion
from control_plane.agent.adaptive.ports import ToolStore
from control_plane.agent.adaptive.registry.config import RegistryConfig
from control_plane.agent.adaptive.registry.domain.ab import assign
from control_plane.agent.adaptive.registry.domain.fold import RegistryFold
from control_plane.agent.adaptive.registry.domain.govern import (
    exposure,
    visible_digest,
)
from control_plane.agent.adaptive.registry.index import ToolRetriever


class RegistryView:
    """Folded registry state per scope, read incrementally from the log."""

    def __init__(self, store: ToolStore) -> None:
        self.store = store
        self._folds: dict[str, RegistryFold] = {}

    async def fold(self, scope: Scope) -> RegistryFold:
        fold = self._folds.setdefault(scope.key, RegistryFold())
        fresh = await self.store.read_log(scope, after_seq=fold.seq)
        if fresh:
            fold.feed(fresh)
        return fold


class RegistryPolicy:
    def __init__(
        self,
        *,
        config: RegistryConfig,
        view: RegistryView,
        scope: Scope,
        run_id: Optional[str],
        retriever: Optional[ToolRetriever] = None,
    ) -> None:
        self.config = config
        self.view = view
        self.scope = scope
        self.run_id = run_id or ""
        self.retriever = retriever
        #: names loaded into the working set this turn, in load order
        self.loaded: list[str] = []
        self._seed: Optional[list[str]] = None
        #: the governed catalog as of the last ``select``
        self.catalog: dict[str, ToolVersion] = {}
        #: active tools hidden by governance, with why (last ``select``)
        self.hidden: dict[str, str] = {}
        self.on_demand_active = False

    # ---------- selection ----------

    async def governed(
        self, layers: Sequence[tuple[Scope, Mapping[str, ToolRecord]]]
    ) -> tuple[dict[str, ToolVersion], dict[str, str]]:
        """``(exposed versions by name, hidden name -> status)`` after governance
        and experiments, with the user's tool shadowing the tenant's."""
        merged: dict[str, tuple[ToolRecord, RegistryFold]] = {}
        for layer_scope, records in layers:
            fold = await self.view.fold(layer_scope)
            for name, record in records.items():
                if record.state is ToolState.ACTIVE and record.active is not None:
                    merged[name] = (record, fold)
                else:
                    merged.pop(name, None)
        exposed: dict[str, ToolVersion] = {}
        hidden: dict[str, str] = {}
        for name, (record, fold) in merged.items():
            ex = exposure(
                record,
                fold,
                policy=self.config.enable_policy,
                scope_user=self.scope.user_id,
            )
            if ex.version is None:
                hidden[name] = ex.status
                continue
            exposed[name] = self._arm(name, record, fold, ex.version)
        return exposed, hidden

    def _arm(
        self, name: str, record: ToolRecord, fold: RegistryFold, shown: ToolVersion
    ) -> ToolVersion:
        for exp in fold.experiments.values():
            if exp.kind != "tool" or exp.name != name or exp.state != "started":
                continue
            if assign(exp.experiment, self.run_id, exp.split_b) != "b":
                return shown
            for entry in record.entries:
                v = entry.version
                if v.hash != exp.b_hash:
                    continue
                if self.config.governs and visible_digest(v) != visible_digest(shown):
                    return shown  # an unapproved description is never trialled
                return v
        return shown

    async def select(
        self, layers: Sequence[tuple[Scope, Mapping[str, ToolRecord]]]
    ) -> list[ToolVersion]:
        exposed, hidden = await self.governed(layers)
        self.catalog, self.hidden = exposed, hidden
        cfg = self.config
        self.on_demand_active = cfg.on_demand and len(exposed) >= cfg.bind_all_below
        if not self.on_demand_active:
            return [exposed[n] for n in sorted(exposed)]
        if self._seed is None:
            self._seed = await self._recent(exposed)
        names: list[str] = []
        for n in (*cfg.pinned, *self._seed, *self.loaded):
            if n in exposed and n not in names:
                names.append(n)
        if len(names) > cfg.working_set_max:
            keep_first = [n for n in names if n in cfg.pinned]
            rest = [n for n in names if n not in cfg.pinned]
            names = keep_first + rest[-max(0, cfg.working_set_max - len(keep_first)) :]
        return [exposed[n] for n in names]

    async def _recent(self, exposed: Mapping[str, ToolVersion]) -> list[str]:
        if self.config.recent_k <= 0:
            return []
        fold = await self.view.fold(self.scope)
        used = [
            (use.last_ms, name)
            for (kind, name), use in fold.usage.items()
            if kind == "tool" and name in exposed and use.last_ms
        ]
        newest = sorted(used, reverse=True)[: self.config.recent_k]
        return sorted(name for _, name in newest)

    # ---------- the working set, as the agent grows it ----------

    def load(self, name: str) -> bool:
        """Add ``name`` to the working set for the next round."""
        if name in self.catalog and name not in self.loaded:
            self.loaded.append(name)
            return True
        return False

    def bound(self) -> list[str]:
        cfg = self.config
        names = [
            n
            for n in (*cfg.pinned, *(self._seed or ()), *self.loaded)
            if n in self.catalog
        ]
        return list(dict.fromkeys(names))


__all__ = ["RegistryPolicy", "RegistryView"]
