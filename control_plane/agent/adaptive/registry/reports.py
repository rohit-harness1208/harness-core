"""Read-side registry reports: entries, metrics, usage, pending decisions,
stale and dead entries, author feedback, experiments. Pure reads of the log;
shared by the agent's read-only ``registry`` op and the owner-facing admin.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Optional, Sequence

from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolRecord, ToolState
from control_plane.agent.adaptive.ports import Clock, ToolStore
from control_plane.agent.adaptive.registry.config import RegistryConfig
from control_plane.agent.adaptive.registry.domain.ab import Guardrails, decide
from control_plane.agent.adaptive.registry.domain.fold import (
    RegistryFold,
    merge_folds,
)
from control_plane.agent.adaptive.registry.domain.govern import pending_diffs
from control_plane.agent.adaptive.registry.domain.metrics import (
    DEFAULT_SLAS,
    Entry,
    author_feedback,
    registry_metrics,
    stale_or_dead,
    usage_row,
)
from control_plane.agent.adaptive.registry.policy import RegistryView

#: Supplies skill entries (name, hash) when skills are on; None = tools only.
SkillEntries = Callable[[], Awaitable[Sequence[Entry]]]


class RegistryReports:
    def __init__(
        self,
        *,
        store: ToolStore,
        view: RegistryView,
        scope: Scope,
        config: RegistryConfig,
        clock: Clock,
        skills: Optional[SkillEntries] = None,
    ) -> None:
        self.store, self.view, self.scope = store, view, scope
        self.config, self.clock, self.skills = config, clock, skills

    async def layers(self) -> list[tuple[Scope, dict[str, ToolRecord]]]:
        out: list[tuple[Scope, dict[str, ToolRecord]]] = []
        if not self.scope.is_tenant:
            out.append(
                (
                    self.scope.tenant_scope(),
                    dict((await self.store.load(self.scope.tenant_scope())).records),
                )
            )
        out.append((self.scope, dict((await self.store.load(self.scope)).records)))
        return out

    async def fold(self) -> RegistryFold:
        user = await self.view.fold(self.scope)
        if self.scope.is_tenant:
            return user
        return merge_folds(await self.view.fold(self.scope.tenant_scope()), user)

    async def entries(self) -> list[Entry]:
        found: dict[str, Entry] = {}
        for _, records in await self.layers():
            for name, record in records.items():
                if record.state is ToolState.ACTIVE and record.active is not None:
                    found[name] = Entry(
                        "tool", name, record.active.hash, record.active.created_at_ms
                    )
                else:
                    found.pop(name, None)
        entries = [found[n] for n in sorted(found)]
        if self.skills is not None:
            entries += list(await self.skills())
        return entries

    def _sla(self, fold: RegistryFold, entry: Entry):
        slas = self.config.slas or DEFAULT_SLAS
        meta = fold.meta.get((entry.kind, entry.name))
        return slas.get(
            meta.tier if meta else "experimental", DEFAULT_SLAS["experimental"]
        )

    async def pending(
        self, fold: Optional[RegistryFold] = None
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for layer_scope, records in await self.layers():
            layer_fold = await self.view.fold(layer_scope)
            out += pending_diffs(
                records,
                layer_fold,
                policy=self.config.enable_policy,
                scope_user=self.scope.user_id,
            )
        return out

    async def metrics(self) -> dict[str, Any]:
        fold, entries = await self.fold(), await self.entries()
        pending = len(await self.pending()) if self.config.governs else 0
        return registry_metrics(
            fold,
            entries,
            self.clock.now_ms(),
            slas=self.config.slas or DEFAULT_SLAS,
            rule=self.config.staleness,
            pending=pending,
        )

    async def usage(
        self, name: Optional[str] = None, limit: int = 20
    ) -> dict[str, Any]:
        fold, entries = await self.fold(), await self.entries()
        now = self.clock.now_ms()
        rows = [
            usage_row(fold, e, now, self._sla(fold, e), self.config.staleness)
            for e in entries
            if name is None or e.name == name
        ]
        rows.sort(key=lambda r: (-r["calls"], r["name"]))
        return {"entries": rows[: max(1, min(limit, 100))], "total": len(rows)}

    async def stale(self) -> list[dict[str, Any]]:
        fold, entries = await self.fold(), await self.entries()
        now = self.clock.now_ms()
        out = []
        for e in entries:
            health = stale_or_dead(
                fold.usage.get((e.kind, e.name)), e, now, self.config.staleness
            )
            if health:
                out.append({"kind": e.kind, "name": e.name, "health": health})
        return out

    async def feedback(self) -> dict[str, list[dict[str, Any]]]:
        fold, entries = await self.fold(), await self.entries()
        return author_feedback(
            fold,
            entries,
            self.clock.now_ms(),
            slas=self.config.slas or DEFAULT_SLAS,
            rule=self.config.staleness,
        )

    async def experiments(self) -> list[dict[str, Any]]:
        fold = await self.fold()
        out = []
        for exp in fold.experiments.values():
            use = fold.usage.get((exp.kind, exp.name))
            a = use.arms.get(exp.a_hash) if use else None
            b = use.arms.get(exp.b_hash) if use else None
            from control_plane.agent.adaptive.registry.domain.fold import Arm

            verdict = decide(
                a or Arm(), b or Arm(), Guardrails.from_dict(exp.guardrails)
            )
            out.append(
                {
                    "experiment": exp.experiment,
                    "name": exp.name,
                    "state": exp.state,
                    "winner": exp.winner,
                    "a": {
                        "n": (a.n if a else 0),
                        "success": round(a.success, 3) if a else None,
                    },
                    "b": {
                        "n": (b.n if b else 0),
                        "success": round(b.success, 3) if b else None,
                    },
                    "verdict": {
                        "action": verdict.action,
                        "reasons": list(verdict.reasons),
                    },
                }
            )
        return out

    async def view_named(
        self, view: str, name: Optional[str], limit: int
    ) -> dict[str, Any]:
        if view == "metrics":
            return {"metrics": await self.metrics()}
        if view == "usage":
            return await self.usage(name, limit)
        if view == "pending":
            return {"pending": await self.pending()}
        if view == "stale":
            return {"stale": await self.stale()}
        if view == "feedback":
            return {"feedback": await self.feedback()}
        if view == "experiments":
            return {"experiments": await self.experiments()}
        raise KeyError(view)


VIEWS = ("metrics", "usage", "pending", "stale", "feedback", "experiments")

__all__ = ["RegistryReports", "SkillEntries", "VIEWS"]
