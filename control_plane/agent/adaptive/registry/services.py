"""Wiring of registry-scale: one object ``AdaptiveServices.registry`` holds.

Off unless a deployment sets it. ``wire`` makes the per-turn pieces (policy,
the wrapped ``tool`` forge, the invoker hint) so ``AdaptiveServices.toolbelt``
changes by a few lines; ``admin`` makes the owner-facing admin for a scope.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Optional, Sequence

from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.forge import Forge
from control_plane.agent.adaptive.ports import ArtifactStore, Clock, IdGen, ToolStore
from control_plane.agent.adaptive.registry.admin import RegistryAdmin
from control_plane.agent.adaptive.registry.config import RegistryConfig
from control_plane.agent.adaptive.registry.domain.metrics import Entry
from control_plane.agent.adaptive.registry.extension import RegistryForge
from control_plane.agent.adaptive.registry.index import ToolRetriever
from control_plane.agent.adaptive.registry.policy import RegistryPolicy, RegistryView
from control_plane.agent.adaptive.registry.reports import RegistryReports

READ_HINT = (
    " - read it back with tool(op='read', artifact=<that ref>, offset, limit, fields)"
)


@dataclasses.dataclass
class Wired:
    policy: RegistryPolicy
    forge: RegistryForge
    reports: RegistryReports
    read_hint: str
    projection: bool


@dataclasses.dataclass
class RegistryServices:
    config: RegistryConfig
    view: RegistryView
    retriever: Optional[ToolRetriever] = None

    @classmethod
    def build(
        cls,
        *,
        store: ToolStore,
        config: Optional[RegistryConfig] = None,
        retriever: Optional[ToolRetriever] = None,
    ) -> RegistryServices:
        return cls(config or RegistryConfig(), RegistryView(store), retriever)

    def wire(
        self,
        *,
        store: ToolStore,
        scope: Scope,
        run_id: Optional[str],
        forge: Forge,
        clock: Clock,
        artifacts: Optional[ArtifactStore],
        learning: Any = None,
    ) -> Wired:
        cfg = self.config
        policy = RegistryPolicy(
            config=cfg,
            view=self.view,
            scope=scope,
            run_id=run_id,
            retriever=self.retriever,
        )

        skills = None
        if learning is not None:

            async def skills() -> Sequence[Entry]:
                visible = await learning.skills.visible(scope)
                return [
                    Entry("skill", n, v.version.hash, 0)
                    for n, v in sorted(visible.items())
                    if v.origin != "platform"
                ]

        reports = RegistryReports(
            store=store,
            view=self.view,
            scope=scope,
            config=cfg,
            clock=clock,
            skills=skills,
        )
        wrapped = RegistryForge(
            forge,
            config=cfg,
            policy=policy,
            reports=reports,
            retriever=self.retriever,
            artifacts=artifacts,
        )
        readable = artifacts is not None and cfg.readable_artifacts
        return Wired(
            policy, wrapped, reports, READ_HINT if readable else "", cfg.projection
        )

    def admin(
        self,
        *,
        store: ToolStore,
        scope: Scope,
        forge: Forge,
        clock: Clock,
        ids: IdGen,
        learning: Any = None,
    ) -> RegistryAdmin:
        """The owner-facing admin for ``scope`` (a person's door, not the agent's)."""
        reports = RegistryReports(
            store=store,
            view=self.view,
            scope=scope,
            config=self.config,
            clock=clock,
            skills=_skill_entries(learning, scope) if learning is not None else None,
        )
        return RegistryAdmin(
            store=store,
            scope=scope,
            forge=forge,
            view=self.view,
            reports=reports,
            config=self.config,
            clock=clock,
            ids=ids,
            skills=learning.skills if learning is not None else None,
        )


def _skill_entries(learning: Any, scope: Scope):
    async def skills() -> Sequence[Entry]:
        visible = await learning.skills.visible(scope)
        return [
            Entry("skill", n, v.version.hash, 0)
            for n, v in sorted(visible.items())
            if v.origin != "platform"
        ]

    return skills


__all__ = ["READ_HINT", "RegistryServices", "Wired"]
