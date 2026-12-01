"""The adaptive add-on of the ``deep_agent`` runtime: the agent builds its own tools.

A client turns it on in its ``config.yaml``::

    agent_runtime: deep_agent
    adaptive:
      enabled: true
      tool_store: db        # memory | file | db: where the tools it writes are kept

The kernel builds one ``AdaptiveAddon`` from the ``adaptive`` block
(``AgentKernel.addons``) and hands it to the runtime. It is not a runtime of its own: each
turn the runtime calls ``begin_turn`` and gets an ``AdaptiveTurn`` back, which supplies

- the middleware that gives the deep agent the ``tool`` meta-tool (create, read, list,
  update, delete, test, rollback) and the tools it created, natively, from the next round;
- a section for the system prompt (how to use ``tool``, the design system, the skills);
- the events around the stream (UI cards, the tool catalog, the learner's records).

The agent has one visible tool, ``tool``. The tools it creates are versioned, checked by
the safety gate, tested in the sandbox, stored per tenant and user, and bound natively on
the next round. Design and decisions: ``control_plane/agent/adaptive/DESIGN.md``.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from libs.logging.logging import get_logger

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.domain.policy import PolicyEngine, rules_for
from control_plane.agent.adaptive.learning.trace import request_text
from control_plane.agent.adaptive.presenter import on_screen
from control_plane.agent.adaptive.seeds import SeedCatalog
from control_plane.agent.adaptive.services import AdaptiveServices
from control_plane.agent.adaptive.status import StatusOut, conversation_so_far
from control_plane.agent.adaptive.turn import (
    MAX_ROUNDS,
    AdaptiveTurn,
    prompt_section,
    skill_blocks,
)
from control_plane.agent.adaptive.ui.modes import effective_modes
from control_plane.tenancy import client_extensions, get_tenant_context

logger = get_logger(__name__)


class AdaptiveAddon:
    """The self-extending tool capability, for one deployment."""

    name = "adaptive"

    def __init__(
        self,
        config: Any = None,
        *,
        services: Optional[AdaptiveServices] = None,
        services_factory: Optional[Callable[[], AdaptiveServices]] = None,
        seed_catalog: Optional[SeedCatalog] = None,
        max_rounds: int = MAX_ROUNDS,
        presenter_factory: Optional[Callable[..., Any]] = None,
        status_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.config = config
        #: builds a turn's status narrator (the kernel resolves ``adaptive.status``); None: no status lines
        self._status_factory = status_factory
        #: builds a turn's sidecar presenter (the kernel resolves ``adaptive.presenter``); None: inline
        self._presenter_factory = presenter_factory
        self.max_rounds = max_rounds
        self._services = services
        #: builds the services on first use (the kernel passes the deployment's wiring)
        self._services_factory = services_factory
        #: starter tools: given here (tests) or the tenant's pack registers one
        self._seed_catalog = seed_catalog
        self._policy_set = False
        self._seeded: set[str] = set()
        self._seed_lock = asyncio.Lock()

    @property
    def services(self) -> AdaptiveServices:
        if self._services is None:
            if self._services_factory is None:
                raise RuntimeError("the adaptive add-on has no services to run on")
            self._services = self._services_factory()
        if not self._policy_set:
            self._services.policy = self._policy()
            self._policy_set = True
        return self._services

    async def begin_turn(
        self,
        context: Any,
        tools: list,
        runner: Any,
        model: Any = None,
        prompt: Any = None,
    ) -> AdaptiveTurn:
        """Set up one turn: seed the tenant's starter tools once, resolve the design
        system, build the toolbelt (``tools`` are the session's own tools) and the
        turn's prompt section."""
        # the status line is written while everything else below is still being set up
        status, status_out = self._start_status(context)
        await self._ensure_seeds(context.tenant_id)
        design = DesignSystem.from_metadata(context.session_metadata)
        if design.empty:  # the frontend sent none: the client's configured default
            design = self._configured_design()
        belt = self.services.toolbelt(context, tools, design)
        presenter = self._presenter(context, design, belt)
        if presenter is not None and presenter.tool is not None:
            belt.base_tools = (*belt.base_tools, presenter.tool)
        wants_request = self.services.learning or self.services.catalog
        request = request_text(context.messages) if wants_request else ""
        core, tail = await skill_blocks(belt, request)
        if presenter is not None:
            seen = on_screen(self.services.book_for(context))
            tail = "\n\n".join(part for part in (tail, seen) if part)
        if self.services.catalog is not None:
            found = await self.services.catalog.prefetch(context, request)
            tail = "\n\n".join(part for part in (tail, found) if part)
        return AdaptiveTurn(
            self.services,
            context,
            belt,
            design,
            runner,
            prompt=_with(prompt_section(design, self.services, core, tail), presenter),
            request=request,
            max_rounds=self.max_rounds,
            model=model,
            base_prompt=prompt,
            presenter=presenter.hub if presenter is not None else None,
            presenter_auto=bool(presenter is not None and presenter.auto),
            status=status,
            status_out=status_out,
        )

    def _presenter(self, context: Any, design: DesignSystem, belt: Any) -> Any:
        """The sidecar presenter for this turn when the client turned it on (else None: the
        agent builds its own cards)."""
        if self._presenter_factory is None:
            return None
        services = self.services
        if not services.data_refs or belt.invoker.ui is None:
            logger.warning("[adaptive] the presenter needs data_refs: using inline")
            return None
        return self._presenter_factory(
            self._presenter_model(),
            belt.invoker.ui,
            design,
            services.results_for(context),
            kinds=tuple(
                m
                for m in effective_modes(design, services.ui_modes)
                if m in ("react", "html")
            )
            or ("react", "html"),
            auto=getattr(self.config, "presenter_start", "agent") == "auto",
        )

    def _start_status(self, context: Any) -> tuple[Any, Any]:
        """Start this turn's status narrator (None when the client has the status off, or it cannot start)."""
        if self._status_factory is None:
            return None, None
        try:
            out = StatusOut()
            narrator = self._status_factory(self._status_model(), out.emit)
            narrator.begin(
                request_text(context.messages), conversation_so_far(context.messages)
            )
            return narrator, out
        except Exception as error:  # the status never stops a turn from starting
            logger.warning("[adaptive] no status for this turn: %s", error)
            return None, None

    def _status_model(self) -> Any:
        from control_plane.agent.adaptive.learning.gateway_model import (
            GatewayLearnerModel,
        )
        from control_plane.connectors.llm.gateway import LlmGateway

        return GatewayLearnerModel(
            LlmGateway.for_client(get_tenant_context().config),
            use_case=self.config.status_use_case,
            reasoning_effort="none",
        )

    def _presenter_model(self) -> Any:
        from control_plane.agent.adaptive.learning.gateway_model import (
            GatewayLearnerModel,
        )
        from control_plane.connectors.llm.gateway import LlmGateway

        return GatewayLearnerModel(
            LlmGateway.for_client(get_tenant_context().config),
            use_case=self.config.presenter_use_case,
            reasoning_effort=getattr(self.config, "presenter_reasoning", "low"),
        )

    async def warm(self, tenant_id: str) -> None:
        """Startup: build what the first turn would otherwise build (the data catalog's index)."""
        if self.services.catalog is not None:
            await self.services.catalog.warm(tenant_id)

    # ------------------------------------------------------------------------------ setup

    def _policy(self) -> PolicyEngine:
        """The gate's policy engine, from the config's ``approvals`` (an add-on built with
        no config, as in unit tests, keeps the services' own)."""
        approvals = getattr(self.config, "approvals", None)
        if approvals is None:
            return self._services.policy
        if approvals.new_tools == "person" and self._services.trust is None:
            raise RuntimeError(
                "adaptive.approvals.new_tools: person needs the trust layer "
                "(ADAPTIVE_TRUST_ENABLED), which holds the approval desk"
            )
        return PolicyEngine(rules_for(approvals.policy, approvals.new_tools))

    def _configured_design(self) -> DesignSystem:
        """``adaptive.design_system`` of the deployment's ``config.yaml`` (empty when
        unset or when no client config is known, as in unit tests)."""
        try:
            raw = get_tenant_context().config.adaptive.design_system
        except Exception:
            return DesignSystem()
        return DesignSystem.from_metadata({"design_system": raw.model_dump()})

    def _catalog_for(self, tenant_id: str) -> Optional[SeedCatalog]:
        if self._seed_catalog is not None:
            return self._seed_catalog
        try:
            return client_extensions(tenant_id).get(SeedCatalog)
        except Exception:  # no pack, or the pack ships none
            return None

    async def _ensure_seeds(self, tenant_id: Optional[str]) -> None:
        """Install the tenant's starter tools once per process; never fails a turn."""
        if not tenant_id or tenant_id in self._seeded:
            return
        async with self._seed_lock:
            if tenant_id in self._seeded:
                return
            try:
                catalog = self._catalog_for(tenant_id)
                specs = catalog.tools(tenant_id) if catalog else ()
                rows = (
                    await self.services.seed_tenant(tenant_id, specs) if specs else []
                )
                for row in rows:
                    if row["outcome"] == "rejected":
                        logger.warning(
                            "[adaptive] seed tool %s rejected: %s",
                            row["name"],
                            row.get("reason"),
                        )
            except Exception as error:
                logger.warning("[adaptive] seeding failed for %s: %s", tenant_id, error)
            self._seeded.add(tenant_id)


def _with(prompt: str, presenter: Any) -> str:
    return f"{prompt}\n\n{presenter.prompt}" if presenter is not None else prompt


__all__ = ["AdaptiveAddon"]
