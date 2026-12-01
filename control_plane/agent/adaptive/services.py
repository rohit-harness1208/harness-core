"""Wiring: the ports an adaptive turn needs, and how a turn's toolbelt is built.

``AdaptiveServices`` holds the injectable adapters once per process (store,
executor, clock, ids, approver, ...). ``toolbelt`` makes the per-turn pieces
(scope from the turn's identity, recorder, invoker, gate, forge, belt).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.design import DEFAULT_UI_MODES, DesignSystem
from control_plane.agent.adaptive.domain.events import Actor
from control_plane.agent.adaptive.domain.policy import PolicyEngine
from control_plane.agent.adaptive.domain.report import Limits
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.ui_artifact import ArtifactBook
from control_plane.agent.adaptive.exposure import ForgeTool, Toolbelt
from control_plane.agent.adaptive.forge import Forge
from control_plane.agent.adaptive.gate import DefaultGate, StaticRules
from control_plane.agent.adaptive.gate.rules import DEFAULT_RULES
from control_plane.agent.adaptive.invoker import Invoker
from control_plane.agent.adaptive.learning.services import LearningServices
from control_plane.agent.adaptive.learning.tool import SKILL_NAME, SkillTool, TracedTool
from control_plane.agent.adaptive.ports import (
    Approver,
    ArtifactStore,
    Clock,
    IdGen,
    Scrubber,
    ToolExecutor,
    ToolStore,
)
from control_plane.agent.adaptive.recorder import Recorder
from control_plane.agent.adaptive.registry.services import RegistryServices
from control_plane.agent.adaptive.trust.services import TrustServices
from control_plane.agent.adaptive.ui.mcp_apps_check import McpAppPolicy
from control_plane.agent.adaptive.ui.modes import effective_modes
from control_plane.agent.adaptive.ui.pipeline import UiPipeline
from control_plane.agent.adaptive.ui.quality import QualityGate
from control_plane.agent.adaptive.ui.results import ResultBook
from control_plane.agent.tools.base import BaseTool
from control_plane.connectors.llm.hygiene import ChainedScrubber, GatewayHygiene


@dataclasses.dataclass
class AdaptiveServices:
    store: ToolStore
    executor: ToolExecutor
    clock: Clock
    ids: IdGen
    approver: Approver
    artifacts: Optional[ArtifactStore] = None
    scrubber: Optional[Scrubber] = None
    limits: Limits = Limits()
    rules: StaticRules = DEFAULT_RULES
    policy: PolicyEngine = dataclasses.field(default_factory=PolicyEngine)
    #: False: discovery only (list/read/test), no create/update/delete/rollback.
    writes: bool = True
    #: The trust layer (approvals, mediated io, broker). None: off, and risky
    #: capabilities are refused as before.
    trust: Optional[TrustServices] = None
    #: render probe + screener for generated UI (None: static checks only)
    quality: Optional[QualityGate] = None
    #: UI modes a client gets when it states none (declarative needs a catalog)
    ui_modes: tuple[str, ...] = DEFAULT_UI_MODES
    #: what the host lets an ``mcp_app`` view ask for (default: nothing outside itself)
    mcp_policy: McpAppPolicy = dataclasses.field(default_factory=McpAppPolicy)
    #: live artifacts per conversation (process lifetime; phase 2: the log)
    books: dict[str, ArtifactBook] = dataclasses.field(default_factory=dict)
    #: data by reference: a card binds the results of the data tools instead of copying them
    data_refs: bool = False
    results: dict[str, ResultBook] = dataclasses.field(default_factory=dict)

    def book_for(self, context: Any) -> ArtifactBook:
        thread = getattr(context, "thread_id", "") or getattr(context, "session_id", "")
        key = f"{context.tenant_id}\x00{getattr(context, 'user_id', '')}\x00{thread}"
        if key not in self.books and len(self.books) >= 256:
            self.books.pop(next(iter(self.books)))
        return self.books.setdefault(key, ArtifactBook())

    def results_for(self, context: Any) -> ResultBook:
        thread = getattr(context, "thread_id", "") or getattr(context, "session_id", "")
        key = f"{context.tenant_id}\x00{getattr(context, 'user_id', '')}\x00{thread}"
        if key not in self.results and len(self.results) >= 256:
            self.results.pop(next(iter(self.results)))
        return self.results.setdefault(key, ResultBook())

    #: Learning and watching (skills, traces, the learner); None = off.
    learning: Optional[LearningServices] = None
    #: Registry at scale (on-demand tools, projection, governance); None = off.
    registry: Optional[RegistryServices] = None
    #: Gateway hygiene (attribution tags, PII scrubbing, guard); None = off.
    hygiene: Optional[GatewayHygiene] = None
    #: the data catalog (``CatalogHub``): what exists, put in front of the agent per request
    catalog: Optional[Any] = None

    def scope_for(self, context: Any) -> Scope:
        """The turn's scope. With no user the scope is the tenant's, which is
        read-only: nothing can be created without an identity (fail closed)."""
        return Scope(context.tenant_id, context.user_id or None)

    async def seed_tenant(
        self, tenant_id: str, specs: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """Install a client's starter tools in the tenant scope, through the gate.

        Idempotent: an unchanged seed is a no-op, a changed one a new version,
        a rejected one is reported and changes nothing. Returns one row per
        spec: ``{name, outcome: created|updated|unchanged|rejected, reason?}``.
        Seeds are gated without a design system (none is known at startup);
        every live call is still checked against the turn's.
        """
        scope = Scope(tenant_id)
        recorder = self.recorder_for(scope, Actor("seed", None), scrubber=self.scrubber)
        invoker = Invoker(
            self.executor,
            limits=self.limits,
            scrubber=self.scrubber,
            artifacts=self.artifacts,
        )
        gate = DefaultGate(
            scope=scope,
            invoker=invoker,
            approver=self.approver,
            engine=self.policy,
            rules=self.rules,
        )
        forge = Forge(
            store=self.store,
            gate=gate,
            scope=scope,
            clock=self.clock,
            ids=self.ids,
            recorder=recorder,
            trusted=True,
        )
        rows: list[dict[str, Any]] = []
        for spec in specs:
            body = {k: v for k, v in spec.items() if k != "op"}
            body.setdefault("reason", "seed")
            result = await forge.handle({**body, "op": "create"})
            outcome = "created"
            if not result["ok"] and result["error"]["code"] == "already_exists":
                result = await forge.handle({**body, "op": "update"})
                outcome = "updated"
            if not result["ok"]:
                error = result["error"]
                if "already has exactly this content" in error.get("message", ""):
                    outcome, result = "unchanged", {"ok": True}
                else:
                    outcome = "rejected"
            row = {"name": spec.get("name"), "outcome": outcome}
            if outcome == "rejected":
                row["reason"] = result["error"].get("message", "")
                row["violations"] = result["error"].get("violations", [])
            rows.append(row)
        return rows

    def registry_admin(self, context: Any) -> Any:
        """The owner-facing registry admin for the turn's scope (needs
        ``registry``): enable, approve, reject, archive, evals, experiments."""
        if self.registry is None:
            raise RuntimeError("registry is not configured")
        belt = self.toolbelt(context)
        return self.registry.admin(
            store=self.store,
            scope=belt.scope,
            forge=belt.forge,
            clock=self.clock,
            ids=self.ids,
            learning=self.learning,
        )

    def recorder_for(
        self,
        scope: Scope,
        actor: Actor,
        *,
        scrubber: Optional[Scrubber] = None,
        capture: bool = False,
    ) -> Recorder:
        """The one place a recorder is built (turns and seeding): ``capture``
        keeps tool traces for the learner (never for seeds)."""
        return Recorder(
            self.store, scope, actor, self.ids, capture=capture, scrubber=scrubber
        )

    def toolbelt(
        self,
        context: Any,
        base_tools: Sequence[BaseTool] = (),
        design: Optional[DesignSystem] = None,
    ) -> Toolbelt:
        scope = self.scope_for(context)
        learning = self.learning
        actor = Actor("adaptive", context.run_id)
        executor, gate_executor = self.executor, self.executor
        approver, desk, io_check = self.approver, None, None
        scrubber = self.scrubber
        if self.trust is not None:
            gate_executor, executor = self.trust.executors(scope, actor, self.executor)
            approver, desk, io_check = (
                self.trust.approver,
                self.trust.approvals,
                self.trust.io_check,
            )
            scrubber = scrubber or self.trust.scrubber()
        # Hygiene (off by default): PII scrubbing joins the exact-value scrubber,
        # for what is recorded and, separately, for what tools return.
        record_scrubber, call_scrubber = scrubber, scrubber
        if self.hygiene is not None:
            logs = self.hygiene.log_scrubber()
            outputs = self.hygiene.output_scrubber()
            if logs is not None:
                record_scrubber = ChainedScrubber(scrubber, logs)
            if outputs is not None:
                call_scrubber = ChainedScrubber(scrubber, outputs)
        recorder = self.recorder_for(
            scope,
            actor,
            scrubber=record_scrubber,
            capture=bool(learning and learning.config.capture_traces),
        )
        ui = UiPipeline(
            design=design,
            book=self.book_for(context),
            quality=self.quality,
            modes=effective_modes(design, self.ui_modes),
            mcp_policy=self.mcp_policy,
            results=self.results_for(context) if self.data_refs else None,
        )
        invoker = Invoker(
            executor,
            design=design,
            limits=self.limits,
            scrubber=call_scrubber,
            artifacts=self.artifacts,
            ui=ui,
        )
        gate_invoker = (
            invoker
            if gate_executor is executor
            else Invoker(
                gate_executor,
                design=design,
                limits=self.limits,
                scrubber=call_scrubber,
                artifacts=self.artifacts,
                ui=ui,
            )
        )
        gate = DefaultGate(
            scope=scope,
            invoker=gate_invoker,
            approver=approver,
            engine=self.policy,
            rules=self.rules,
            io_check=io_check,
        )
        reserved = frozenset({"tool", SKILL_NAME, *(tool.name for tool in base_tools)})
        forge = Forge(
            store=self.store,
            gate=gate,
            scope=scope,
            clock=self.clock,
            ids=self.ids,
            recorder=recorder,
            reserved=reserved,
            writes=self.writes,
            desk=desk,
        )
        wired = None
        if self.registry is not None:
            wired = self.registry.wire(
                store=self.store,
                scope=scope,
                run_id=context.run_id,
                forge=forge,
                clock=self.clock,
                artifacts=self.artifacts,
                learning=learning,
            )
            invoker.read_hint = wired.read_hint
        forge_tool: Any = ForgeTool(wired.forge if wired else forge)
        tools: Sequence[BaseTool] = base_tools
        layer = None
        if learning is not None:
            # trace the tools that are not in the log by themselves, and add
            # the read-only skill tool
            forge_tool = TracedTool(forge_tool, recorder, op_class="draft")
            tools = tuple(TracedTool(tool, recorder) for tool in base_tools)
            if learning.config.skills:
                layer = learning.layer(scope, recorder)
                tools = (*tools, SkillTool(layer))
        belt = Toolbelt(
            store=self.store,
            scope=scope,
            forge_tool=forge_tool,
            invoker=invoker,
            recorder=recorder,
            base_tools=tools,
            policy=wired.policy if wired else None,
            projection=bool(wired and wired.projection),
        )
        belt.skill_layer = layer
        belt.forge = forge
        return belt


__all__ = ["AdaptiveServices"]
