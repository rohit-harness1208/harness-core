"""Build the adaptive agent's learning services from the client's ``adaptive`` config.

``adaptive.skills`` turns on the skill registry: the pack's SKILL.md files are indexed and
matched to each request. ``adaptive.learner`` adds the learner, which writes new skills
from finished runs under cost budgets. Both off: nothing here runs and the harness behaves
as before.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any, Optional

from libs.logging.logging import get_logger

from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.learning.config import LearningConfig
from control_plane.agent.adaptive.learning.curator import Curator
from control_plane.agent.adaptive.learning.embeddings import ConnectorEmbedder
from control_plane.agent.adaptive.learning.gateway_model import GatewayLearnerModel
from control_plane.agent.adaptive.learning.services import LearningServices
from control_plane.agent.adaptive.learning.skills import PlatformSkills
from control_plane.agent.adaptive.ports import Clock, IdGen, ToolStore
from control_plane.connectors.llm.gateway import LlmGateway
from control_plane.tenancy import get_tenant_context
from control_plane.tenancy.services.packs import pack_location

logger = get_logger(__name__)

LEARNER_USE_CASE = "adaptive_learner"
#: the curator writes and rewrites code, so it runs on the agent's own model
CURATOR_USE_CASE = "pre_call_agent"
#: one curator pass per this many finished runs of a scope (it costs a model call)
CURATE_EVERY_RUNS = 10


def platform_skills(tenant: str, folder: str) -> PlatformSkills:
    """The pack's SKILL.md files (``<pack>/<folder>/<name>/SKILL.md``)."""
    location = pack_location(tenant)
    return PlatformSkills.from_directory(
        location.directory / folder if location else None
    )


def build_learning(
    store: ToolStore, ids: IdGen, clock: Clock
) -> Optional[LearningServices]:
    """``None`` unless the client turned the registry or the learner on."""
    try:
        context = get_tenant_context()
    except Exception:  # no client config (unit tests build services themselves)
        return None
    cfg = context.config.adaptive
    if not (cfg.skills.enabled or cfg.learner):
        return None
    config = LearningConfig(
        skills=cfg.skills.enabled,
        prefetch=cfg.skills.prefetch if cfg.skills.enabled else "off",
        retrieval=cfg.skills.retrieval,
        prefetch_k=cfg.skills.prefetch_k,
        capture_traces=cfg.learner,
    )
    model = (
        GatewayLearnerModel(
            LlmGateway.for_client(context.config), use_case=LEARNER_USE_CASE
        )
        if cfg.learner
        else None
    )
    services = LearningServices.build(
        store=store,
        ids=ids,
        clock=clock,
        config=config,
        platform=platform_skills(context.config.name, cfg.skills.dir),
        model=model,
        embedder=ConnectorEmbedder() if config.retrieval == "hybrid" else None,
    )
    if services.learner is not None:
        services.on_run_finished = _inline_pass(services)
    logger.info(
        "[adaptive] learning on: skills=%s prefetch=%s retrieval=%s learner=%s skills_loaded=%d",
        cfg.skills.enabled,
        config.prefetch,
        config.retrieval,
        services.learner is not None,
        len(services.skills.platform.versions),
    )
    return services


def _inline_pass(services: LearningServices, every: int = CURATE_EVERY_RUNS):
    """After a run: one bounded learner pass in the background, one at a time per user,
    and a curator pass every ``every`` finished runs. (A deployment with a queue runs the
    learner as the ``adaptive_learner`` job instead.)"""
    locks: dict[tuple[str, str], asyncio.Lock] = {}
    finished: dict[tuple[str, str], int] = {}

    async def run(scope: Scope, run_id: str) -> None:
        key = (scope.tenant_id, scope.user_id or "")
        lock = locks.setdefault(key, asyncio.Lock())
        finished[key] = finished.get(key, 0) + 1
        curate = services.curator is not None and finished[key] % every == 0

        async def go() -> None:
            async with lock:
                try:
                    await services.learner.run_pass(scope)
                    if curate:
                        report = await services.curator.run(scope)
                        logger.info(
                            "[adaptive] curator: %d tools, %d changed, %d refused, %d skipped",
                            report.tools,
                            report.count("ok"),
                            report.count("rejected"),
                            report.count("skipped"),
                        )
                except Exception as error:  # the learner never fails a user's turn
                    logger.warning("[adaptive] learner pass failed: %s", error)

        asyncio.get_running_loop().create_task(go())

    return run


def attach_curator(services: Any, model: Any = None) -> None:
    """Give the learning services a curator that writes through the scope's own forge
    (the same gate, tests and approvals as the agent's changes). ``services`` is the
    ``AdaptiveServices`` that holds them; no learner, no curator."""
    learning = services.learning
    if learning is None or learning.learner is None:
        return

    def forge_for(scope: Scope) -> Any:
        stamp = uuid.uuid4().hex[:8]
        context = SimpleNamespace(
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            run_id=f"curator-{stamp}",
            session_id=f"curator-{stamp}",
            thread_id="",
            session_metadata={},
        )
        return services.toolbelt(context).forge

    if model is None:
        model = GatewayLearnerModel(
            LlmGateway.for_client(get_tenant_context().config),
            use_case=CURATOR_USE_CASE,
        )
    learning.curator = Curator(store=services.store, model=model, forge_for=forge_for)


__all__ = [
    "CURATOR_USE_CASE",
    "LEARNER_USE_CASE",
    "attach_curator",
    "build_learning",
    "platform_skills",
]
