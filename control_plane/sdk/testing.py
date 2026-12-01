"""Test helpers for client-pack authors: no network, no database, no Docker.

Everything a pack's own tests need to prove "this pack boots and the agent
answers" lives here, so a delivery repo never reaches into core internals:

- ``use_pack(name, path=...)``: run a block as the deployment of that pack
  (its config, extensions, kernel), whether the pack is in ``clients/`` or a
  folder anywhere on disk;
- ``run_scripted_turn(...)``: one chat turn through ``AgentOrchestration`` on
  a scripted model, with the pack's real kernel, prompt, seeds and tools;
- the building blocks: ``ScriptedModel`` with ``call``/``say`` (what the model
  "says"), ``FakeSandbox`` (a restricted subprocess, not a security boundary),
  ``FakeClock``, ``SequentialIds``, ``FaultyStore``, ``scripted_services``.

Example::

    with use_pack("acme", path=Path("acme_pack")):
        result = await run_scripted_turn([say("hello")], "hi")
        assert result.reply == "hello"
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from langchain_core.messages import AIMessage, HumanMessage

from control_plane.agent import AgentOrchestration, RunRequest
from control_plane.agent.adaptive.addon import AdaptiveAddon
from control_plane.agent.adaptive.executor import SandboxToolExecutor
from control_plane.agent.adaptive.services import AdaptiveServices
from control_plane.agent.adaptive.store import MemoryToolStore
from control_plane.agent.adaptive.system import DenyAllApprover
from control_plane.agent.adaptive.testing import (
    FakeClock,
    FakeSandbox,
    FaultyStore,
    ScriptedModel,
    SequentialIds,
    call,
    say,
)
from control_plane.agent.kernel import AgentKernel, current_kernel
from control_plane.agent.runtime.deep_agent import DeepAgent
from control_plane.agent.session.checkpoint import memory_checkpointer
from control_plane.config.process_env import env_override, env_value
from control_plane.config.settings import reset_settings
from control_plane.tenancy import get_tenant_context, load_client_config
from control_plane.tenancy.services import extensions as _extensions
from control_plane.tenancy.services.packs import register_pack, unregister_pack
from control_plane.tenancy.services.tenant_context import (
    get_tenant_context as _tenant_context,
)

Step = Union[AIMessage, Callable[[list], AIMessage]]


def _forget_caches() -> None:
    reset_settings()
    _tenant_context.cache_clear()
    load_client_config.cache_clear()
    _extensions.get_extensions.cache_clear()
    _extensions._client_registry.cache_clear()
    _extensions._is_client.cache_clear()
    current_kernel.cache_clear()


@contextmanager
def use_pack(name: str, path: Optional[Path] = None) -> Iterator[None]:
    """Be the deployment of client ``name`` for the block.

    ``path`` is the pack's folder when it is not under ``clients/`` (a delivery
    repo's package): it is made importable and registered for the block, then
    removed. Caches that hold the previous tenant are cleared on entry and exit.
    """
    added_path = None
    package = None
    if path is not None:
        path = Path(path).resolve()
        package = path.name
        if str(path.parent) not in sys.path:
            sys.path.insert(0, str(path.parent))
            added_path = str(path.parent)
        register_pack(name, package, path)
    _forget_caches()
    try:
        with env_override(
            TENANT_NAME=name, ENVIRONMENT=env_value("ENVIRONMENT") or "test"
        ):
            _forget_caches()
            yield
    finally:
        if path is not None:
            unregister_pack(name)
            for module in [
                m for m in sys.modules if m == package or m.startswith(f"{package}.")
            ]:
                del sys.modules[module]
        if added_path:
            sys.path.remove(added_path)
        _forget_caches()


class ScriptedAdaptiveRuntime(DeepAgent):
    """The ``deep_agent`` runtime with the adaptive add-on, on in-memory ``services``
    (for scripted turns: no sandbox service, no database)."""

    def __init__(
        self,
        services: Optional[AdaptiveServices] = None,
        *,
        config: Any = None,
        seed_catalog: Any = None,
        max_rounds: Optional[int] = None,
        checkpointer: Any = None,
    ) -> None:
        extra = {"max_rounds": max_rounds} if max_rounds else {}
        self.addon = AdaptiveAddon(
            config,
            services=services or scripted_services(),
            seed_catalog=seed_catalog,
            **extra,
        )
        super().__init__(checkpointer or memory_checkpointer, addons=(self.addon,))

    @property
    def services(self) -> AdaptiveServices:
        return self.addon.services


def scripted_services(
    sandbox: Optional[FakeSandbox] = None,
) -> AdaptiveServices:
    """Adaptive services over an in-memory store, a ``FakeSandbox``, a virtual
    clock and sequential ids; risky capabilities are refused (deny-all)."""
    clock, ids = FakeClock(), SequentialIds()
    return AdaptiveServices(
        store=MemoryToolStore(clock),
        executor=SandboxToolExecutor(sandbox or FakeSandbox(), clock, ids),
        clock=clock,
        ids=ids,
        approver=DenyAllApprover(),
    )


class RecordingSessionStore:
    """A session store that keeps the events a turn publishes."""

    def __init__(self) -> None:
        self.events: list[dict] = []
        self.statuses: list[str] = []

    async def publish(self, session_id: str, event: dict) -> None:
        self.events.append(event)

    async def handle_session_run_streaming_status(
        self, session_id: str, status: str, run_id: Any = None
    ) -> None:
        self.statuses.append(status)


@dataclass
class TurnResult:
    """What a scripted turn produced."""

    messages: list = field(default_factory=list)
    events: list = field(default_factory=list)
    model: Optional[ScriptedModel] = None
    kernel: Optional[AgentKernel] = None

    @property
    def reply(self) -> str:
        """The last assistant message's text."""
        for message in reversed(self.messages):
            if message.get("type") == "ai":
                return str(message["data"]["content"])
        return ""

    @property
    def tool_results(self) -> list[str]:
        """The content of every tool message of the whole conversation."""
        return [
            str(m["data"]["content"]) for m in self.messages if m.get("type") == "tool"
        ]


class _ScriptedOrchestration(AgentOrchestration):
    def __init__(self, kernel: AgentKernel, model: ScriptedModel) -> None:
        super().__init__(kernel)
        self._model = model

    def model_for(self, context: Any) -> Any:
        return self._model


async def run_scripted_turn(
    script: Iterable[Step],
    text: str = "hello",
    *,
    services: Optional[AdaptiveServices] = None,
    user_id: str = "user-1",
    provider_user_id: Optional[str] = None,
    session_id: str = "session-1",
    run_id: str = "run-1",
) -> TurnResult:
    """One chat turn of the active pack (``use_pack``) on a scripted model.

    The kernel is built from the pack's config exactly as startup does
    (``AgentKernel.from_config(...).check()``); with the adaptive add-on
    on, the runtime gets in-memory ``services`` so no sandbox service or database
    is needed. The prompt, starter tools, user directory
    and tools are the pack's own. Only the model and the session store are
    stand-ins.
    """
    config = get_tenant_context().config
    kernel = AgentKernel.from_config(config).check()
    store = RecordingSessionStore()
    kernel.__dict__["session_store"] = store
    if config.adaptive_enabled:
        kernel.__dict__["runtime"] = ScriptedAdaptiveRuntime(
            services, checkpointer=kernel.checkpointer
        )
    model = ScriptedModel(list(script))
    request = RunRequest(
        message=HumanMessage(text, id="human-1"),
        session_id=session_id,
        run_id=run_id,
        user_id=user_id,
        provider_user_id=provider_user_id,
    )
    messages = await _ScriptedOrchestration(kernel, model).run(request)
    return TurnResult(messages, store.events, model, kernel)


__all__ = [
    "FakeClock",
    "FakeSandbox",
    "FaultyStore",
    "RecordingSessionStore",
    "ScriptedAdaptiveRuntime",
    "ScriptedModel",
    "SequentialIds",
    "TurnResult",
    "call",
    "run_scripted_turn",
    "say",
    "scripted_services",
    "use_pack",
]
