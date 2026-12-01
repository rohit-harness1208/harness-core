"""The agent kernel: which plugins this deployment runs the agent with.

Everything around the agent is a plugin of a kind, picked by name:

- ``agent_runtime``: the loop (``langgraph_agent``, ``deep_agent``)
- ``sandbox``: where model-written Python runs (``executor``)
- ``session_store``: where a turn's live events go (``redis_stream``)
- ``checkpointer``: where a turn's graph state lives (``memory``)
- ``tool_store``: where the adaptive agent keeps the tools it writes
  (``memory``, ``file``, ``db``)

The registry maps each name to its class (by import path, so a plugin's
dependencies load only when it is chosen). Core defaults apply unless the
client's ``config.yaml`` names another plugin (``agent_runtime``, ``sandbox``).
An unknown or empty name raises ``UnknownPlugin``: ``check()`` imports the
chosen plugins, and the entrypoints call it at startup, so a typo fails there.

Tools: the client's ``config.yaml`` enables core's builtin tools by name
(``builtin_tools``, ``agent.tools.builtin``); the kernel checks the names
(``UnknownPlugin`` for an unknown one, at startup through ``check()``) and
builds them. The rest are the client pack's (its ``ToolProvider``), per
tenant (``agent.tools.registry``).

Voice plugins: what happens around a live call's delegated question (``ready_ack``,
``answer_first``, ``speculate``; ``features.voice.plugins``) is a list of plugins the client's
``config.yaml`` names (``voice_plugins``), checked at startup like the builtin tools.

Add-ons: the ``deep_agent`` runtime takes optional add-ons. The one core has is
the adaptive add-on (``agent.adaptive``, the config's ``adaptive`` block, off by
default, ``agent_runtime: deep_agent`` only): the agent builds its own tools. The
kernel resolves its tool store by name (``TOOL_STORES``: memory, file, db) and
hands the add-on to the runtime, which asks it each turn for tools, middleware
and a stream observer. An unknown store fails in ``__init__``; ``check()`` imports
it.
"""

from __future__ import annotations

from functools import cache, cached_property
from importlib import import_module
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.domain.errors import UnknownPlugin
from control_plane.agent.tools.builtin import (
    BUILTIN_TOOLS,
    builtin_tool_class,
    check_builtin_names,
)
from control_plane.tenancy import get_tenant_context

AGENT_RUNTIME = "agent_runtime"
SANDBOX = "sandbox"
SESSION_STORE = "session_store"
CHECKPOINTER = "checkpointer"

# kind -> name -> "module:attribute"
CORE_PLUGINS: dict[str, dict[str, str]] = {
    AGENT_RUNTIME: {
        "langgraph_agent": "control_plane.agent.runtime.langgraph_agent:LangGraphAgent",
        "deep_agent": "control_plane.agent.runtime.deep_agent:DeepAgent",
    },
    SANDBOX: {
        "executor": "control_plane.connectors.sandbox.executor:ExecutorSandbox",
    },
    SESSION_STORE: {
        "redis_stream": "control_plane.agent.session.redis_stream:RedisStreamingBus",
    },
    CHECKPOINTER: {
        "memory": "control_plane.agent.session.checkpoint:memory_checkpointer",
    },
}

# The adaptive add-on's tool stores, by the config's ``adaptive.tool_store``: name ->
# "module:factory" (called with the clock; the store is sealed with the integrity keys).
TOOL_STORES: dict[str, str] = {
    "memory": "control_plane.agent.adaptive.store.factory:memory_store",
    "file": "control_plane.agent.adaptive.store.factory:file_store",
    "db": "control_plane.agent.adaptive.store.factory:db_store",
}
# Voice-turn plugins, by the config's ``voice_plugins``: name -> "module:Class"
# (``features.voice.plugins``): what happens around a live call's delegated question.
VOICE_PLUGINS: dict[str, str] = {
    "ready_ack": "control_plane.features.voice.plugins.ready_ack:ReadyAck",
    "answer_first": "control_plane.features.voice.plugins.answer_first:AnswerFirst",
    "stream_answer": "control_plane.features.voice.plugins.answer_first:StreamAnswer",
    "speculate": "control_plane.features.voice.plugins.speculate:Speculate",
    "card_aware": "control_plane.features.voice.plugins.card_aware:CardAware",
    "spoken_progress": "control_plane.features.voice.plugins.spoken_progress:SpokenProgress",
}
VOICE_PLUGIN = "voice_plugins"
# Who builds a card, by the config's ``adaptive.presenter``: name -> "module:factory" (None: the
# agent builds its own cards, as it always did).
PRESENTERS: dict[str, Optional[str]] = {
    "inline": None,
    "sidecar": "control_plane.agent.adaptive.presenter:build",
}
# Who writes the status lines the person sees while the agent works, by the config's ``adaptive.status``:
# name -> "module:factory" (None: no status lines).
STATUS_NARRATORS: dict[str, Optional[str]] = {
    "off": None,
    "llm": "control_plane.agent.adaptive.status:build",
}
ADAPTIVE_ADDON = "control_plane.agent.adaptive.addon:AdaptiveAddon"
# What the add-on runs on (store, sandbox, trust, hygiene), wired for this deployment.
ADAPTIVE_SERVICES = "control_plane.agent.runtime.adaptive_wiring:default_services"

DEFAULTS: dict[str, str] = {
    AGENT_RUNTIME: "langgraph_agent",
    SANDBOX: "executor",
    SESSION_STORE: "redis_stream",
    CHECKPOINTER: "memory",
}


def _import(target: str) -> Any:
    module, _, attribute = target.partition(":")
    return getattr(import_module(module), attribute)


class AgentKernel:
    """The deployment's plugins, resolved from names; built once per process."""

    def __init__(
        self,
        choices: Optional[Mapping[str, Optional[str]]] = None,
        registry: Optional[Mapping[str, Mapping[str, str]]] = None,
        builtin_tools: Sequence[str] = (),
        builtin_registry: Optional[Mapping[str, str]] = None,
        adaptive: Any = None,
        voice_plugins: Sequence[str] = (),
        voice_plugin_registry: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.registry = {
            kind: dict(names) for kind, names in (registry or CORE_PLUGINS).items()
        }
        names = dict(DEFAULTS)
        for kind, name in (choices or {}).items():
            if kind not in self.registry:
                raise UnknownPlugin("plugin kind", kind, sorted(self.registry))
            names[kind] = name
        for kind, name in names.items():
            known = sorted(self.registry.get(kind, {}))
            if not name or name not in known:
                raise UnknownPlugin(kind, name, known)
        self.names = names
        self.builtin_registry = dict(builtin_registry or BUILTIN_TOOLS)
        self.builtin_names = check_builtin_names(
            tuple(builtin_tools), self.builtin_registry
        )
        self.voice_plugin_registry = dict(voice_plugin_registry or VOICE_PLUGINS)
        known = sorted(self.voice_plugin_registry)
        for name in voice_plugins:
            if not name or name not in known:
                raise UnknownPlugin(VOICE_PLUGIN, name, known)
        self.voice_plugin_names = tuple(voice_plugins)
        # The adaptive add-on's config, when enabled (else None).
        self.adaptive = adaptive if getattr(adaptive, "enabled", False) else None
        if self.adaptive is not None:
            store = self.adaptive.tool_store
            if store not in TOOL_STORES:
                raise UnknownPlugin("adaptive.tool_store", store, sorted(TOOL_STORES))
            if self.adaptive.status not in STATUS_NARRATORS:
                raise UnknownPlugin(
                    "adaptive.status", self.adaptive.status, sorted(STATUS_NARRATORS)
                )
            if self.adaptive.presenter not in PRESENTERS:
                raise UnknownPlugin(
                    "adaptive.presenter", self.adaptive.presenter, sorted(PRESENTERS)
                )
            if names[AGENT_RUNTIME] != "deep_agent":
                raise UnknownPlugin(
                    "agent_runtime (the adaptive add-on runs on)",
                    names[AGENT_RUNTIME],
                    ["deep_agent"],
                )

        for name in self.voice_plugin_names:
            if self.adaptive is None and getattr(
                _import(self.voice_plugin_registry[name]), "needs_adaptive", False
            ):
                raise UnknownPlugin(
                    f"{VOICE_PLUGIN} {name!r} (needs the adaptive add-on, "
                    "which this client has off)",
                    name,
                    [n for n in sorted(self.voice_plugin_registry) if n != name],
                )

    @classmethod
    def from_config(cls, config: Any) -> AgentKernel:
        """The plugins a client's ``config.yaml`` names (defaults otherwise)."""
        return cls(
            {
                AGENT_RUNTIME: getattr(config, "agent_runtime", None)
                or DEFAULTS[AGENT_RUNTIME],
                SANDBOX: getattr(config, "sandbox", None) or DEFAULTS[SANDBOX],
            },
            builtin_tools=tuple(getattr(config, "builtin_tools", None) or ()),
            adaptive=getattr(config, "adaptive", None),
            voice_plugins=tuple(getattr(config, "voice_plugins", None) or ()),
        )

    def target(self, kind: str) -> Any:
        """The chosen plugin of ``kind`` (its class or factory), imported."""
        return _import(self.registry[kind][self.names[kind]])

    def check(self) -> AgentKernel:
        """Import every chosen plugin (startup check); returns the kernel."""
        for kind in self.names:
            self.target(kind)
        for name in self.builtin_names:
            builtin_tool_class(name, self.builtin_registry)
        for name in self.voice_plugin_names:
            _import(self.voice_plugin_registry[name])
        if self.adaptive is not None:
            _import(ADAPTIVE_ADDON)
            _import(ADAPTIVE_SERVICES)
            _import(TOOL_STORES[self.adaptive.tool_store])
            if PRESENTERS[self.adaptive.presenter]:
                _import(PRESENTERS[self.adaptive.presenter])
            if STATUS_NARRATORS[self.adaptive.status]:
                _import(STATUS_NARRATORS[self.adaptive.status])
            self._check_approvals()
        return self

    def _check_approvals(self) -> None:
        """Approvals by a person need the trust layer, which holds the approval desk:
        a deployment without it fails here, at startup, not on the first chat turn."""
        from control_plane.config import get_settings

        approvals = self.adaptive.approvals
        if (
            approvals.new_tools == "person" or approvals.policy == "ask"
        ) and not get_settings().adaptive_trust.enabled:
            raise RuntimeError(
                "adaptive.approvals asks a person (new_tools: person, the default, or "
                "policy: ask) but the trust layer is off (ADAPTIVE_TRUST_ENABLED=false): "
                "turn it on, or set new_tools: auto and policy: deny"
            )

    @cached_property
    def checkpointer(self) -> Any:
        """A factory of the graph's checkpointer (one per turn)."""
        return self.target(CHECKPOINTER)

    @cached_property
    def runtime(self) -> Any:
        extra = {"addons": self.addons} if self.addons else {}
        return self.target(AGENT_RUNTIME)(checkpointer=self.checkpointer, **extra)

    @cached_property
    def addons(self) -> tuple:
        """The runtime's add-ons: the adaptive one when enabled, else none."""
        if self.adaptive is None:
            return ()
        factory = _import(ADAPTIVE_SERVICES)
        presenter = PRESENTERS[self.adaptive.presenter]
        status = STATUS_NARRATORS[self.adaptive.status]
        return (
            _import(ADAPTIVE_ADDON)(
                self.adaptive,
                services_factory=factory,
                presenter_factory=_import(presenter) if presenter else None,
                status_factory=_import(status) if status else None,
            ),
        )

    @cached_property
    def voice_plugins(self) -> tuple:
        """The client's voice-turn plugins, built once, in config order."""
        return tuple(
            _import(self.voice_plugin_registry[name])()
            for name in self.voice_plugin_names
        )

    @cached_property
    def sandbox(self) -> Any:
        return self.target(SANDBOX)()

    @cached_property
    def tool_store(self) -> Any:
        """The process's one adaptive tool store (built on first use), the one the
        config's ``adaptive.tool_store`` names."""
        from control_plane.agent.adaptive.system import SystemClock

        name = self.adaptive.tool_store if self.adaptive is not None else "memory"
        return _import(TOOL_STORES[name])(SystemClock())

    @cached_property
    def builtin_tools(self) -> dict[str, Any]:
        """The enabled builtin tools, built once, by name in config order."""
        return {
            name: builtin_tool_class(name, self.builtin_registry)()
            for name in self.builtin_names
        }

    @cached_property
    def session_store(self) -> Any:
        """The process's one session store (SSE subscribe; drained on shutdown)."""
        return self.target(SESSION_STORE)()


@cache
def current_kernel() -> AgentKernel:
    """This deployment's kernel (its client's config.yaml)."""
    return AgentKernel.from_config(get_tenant_context().config)


async def run_in_sandbox(
    code: str,
    workdir: Optional[str] = None,
    timeout: float = 15.0,
    data_tar_base64: Optional[str] = None,
) -> tuple[int, str]:
    """Run ``code`` in the deployment's sandbox: ``(exit code, output)``."""
    return await current_kernel().sandbox.run(
        code, workdir=workdir, timeout=timeout, data_tar_base64=data_tar_base64
    )


__all__ = [
    "AGENT_RUNTIME",
    "AgentKernel",
    "CHECKPOINTER",
    "CORE_PLUGINS",
    "DEFAULTS",
    "SANDBOX",
    "SESSION_STORE",
    "TOOL_STORES",
    "current_kernel",
    "run_in_sandbox",
]
