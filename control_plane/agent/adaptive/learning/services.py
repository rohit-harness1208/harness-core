"""Wiring of learning: one object ``AdaptiveServices.learning`` holds.

``LearningServices.build`` assembles the skill store, search, the learner and
its gate from the ports. Without a ``LearnerModel`` skills still work (the
agent reads and searches them) but nothing learns; without a runner or bank
maker a learned skill can only wait for a person.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.learning.config import LearningConfig
from control_plane.agent.adaptive.learning.domain.events import StateCheckpointEvent
from control_plane.agent.adaptive.learning.experiments import SkillExperiments
from control_plane.agent.adaptive.learning.layer import SkillLayer, SkillSearch
from control_plane.agent.adaptive.learning.learner.gate import PromotionGate
from control_plane.agent.adaptive.learning.learner.job import Learner
from control_plane.agent.adaptive.learning.learner.verify import OutcomeVerifier
from control_plane.agent.adaptive.learning.ports import (
    BankMaker,
    Embedder,
    LearnerModel,
    ProbeRunner,
    ReExecutor,
    SkillRouter,
    SkillRunner,
    TurnRunner,
)
from control_plane.agent.adaptive.learning.replay.fold import state_digest
from control_plane.agent.adaptive.learning.router import ModelSkillRouter
from control_plane.agent.adaptive.learning.skills import PlatformSkills, SkillStore
from control_plane.agent.adaptive.ports import Clock, IdGen, ToolStore
from control_plane.agent.adaptive.recorder import Recorder

#: Called after a run finishes: the deployment turns it into a queue message
#: for the learner job (``learning.wiring``). None: nothing is published.
RunFinishedHook = Callable[[Scope, str], Awaitable[None]]


@dataclasses.dataclass
class LearningServices:
    config: LearningConfig
    skills: SkillStore
    search: SkillSearch
    learner: Optional[Learner] = None
    gate: Optional[PromotionGate] = None
    on_run_finished: Optional[RunFinishedHook] = None
    router: Optional[SkillRouter] = None
    #: A/B serving of skill versions (used only when ``config.skill_ab`` is on)
    experiments: Optional[SkillExperiments] = None
    #: keeps the scope's tool catalog small and reliable (``learning.curator``); set by the
    #: runtime once its services exist, because it writes through the scope's forge
    curator: Optional[Any] = None

    @classmethod
    def build(
        cls,
        *,
        store: ToolStore,
        ids: IdGen,
        clock: Clock,
        config: Optional[LearningConfig] = None,
        platform_dir: Optional[Path] = None,
        platform: Optional[PlatformSkills] = None,
        model: Optional[LearnerModel] = None,
        runner: Optional[SkillRunner] = None,
        banks: Optional[BankMaker] = None,
        probes: Optional[ProbeRunner] = None,
        embedder: Optional[Embedder] = None,
        second_model: Optional[LearnerModel] = None,
        reexecutor: Optional[ReExecutor] = None,
        counterfactual: Optional[TurnRunner] = None,
        on_run_finished: Optional[RunFinishedHook] = None,
    ) -> LearningServices:
        config = config or LearningConfig()
        skills = SkillStore(
            store, ids, platform or PlatformSkills.from_directory(platform_dir)
        )
        gate = learner = None
        if model is not None:
            gate = PromotionGate(
                skills=skills,
                model=model,
                config=config,
                runner=runner,
                banks=banks,
                probes=probes,
            )
            learner = Learner(
                store=store,
                skills=skills,
                model=model,
                gate=gate,
                config=config,
                clock=clock,
                verifier=OutcomeVerifier(model, second=second_model, reexec=reexecutor),
                counterfactual=counterfactual,
            )
        return cls(
            config,
            skills,
            SkillSearch(
                embedder if config.retrieval == "hybrid" else None,
                emb_weight=config.fusion_emb_weight,
            ),
            learner,
            gate,
            on_run_finished,
            ModelSkillRouter(model) if model is not None else None,
            SkillExperiments(skills),
        )

    def layer(self, scope: Scope, recorder: Recorder) -> SkillLayer:
        return SkillLayer(
            self.skills,
            scope,
            self.search,
            recorder,
            self.config,
            self.router,
            self.experiments,
        )

    async def checkpoint(self, scope: Scope, recorder: Recorder) -> None:
        """Record the tool catalog's fingerprint (replay verifies it later).
        Never raises: a missed checkpoint only means less to verify."""
        try:
            snapshot = await self.skills.store.load(scope)
            await recorder.record(
                StateCheckpointEvent(
                    digest=state_digest(snapshot.records, snapshot.catalog_version),
                    catalog_version=snapshot.catalog_version,
                )
            )
        except Exception:
            pass


__all__ = ["LearningServices", "RunFinishedHook"]
