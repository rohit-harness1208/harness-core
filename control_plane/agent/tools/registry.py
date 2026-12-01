"""The client's tools: the ``ToolProvider`` socket and the tools of a session.

Copied from ``libs/tenant_contract/workflow_tools.py`` (the old
``WorkflowToolsProvider`` contract, then the ``ChatToolset`` extension point).
Changes: the socket hands out ``BaseTool``s that declare their needs (the
injector fills them, on chat and voice), so ``build_tool_args`` is gone; the
methods are renamed (``tools``, ``tools_for_session``, ``tool_by_name``,
``tool_name``). The tools of one chat session (``session_tools``) are the
client's for the rep's persona/tier, less what core never offers in chat (the
chart tools, as the agent dropped them) and what cannot work for the session
type (as the agent's ``_tools_for_session`` did).

Core's builtin tools (``agent.tools.builtin``) the client enables in its
``config.yaml`` join the client's: where the client's lists place them
(``BuiltinRef``), else before the client's tools. Voice reaches an enabled
builtin by its own route slug (its spec's voice binding) and name.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List, Mapping, Optional

from control_plane.agent.tools.base import BaseTool
from control_plane.agent.tools.builtin import BuiltinRef
from control_plane.agent.tools.injector import check_needs
from control_plane.tenancy import client_extensions


class ToolProvider(ABC):
    """The client's tools for the chat agent, and by name for voice calls."""

    @abstractmethod
    def tools(self, tenant_id: str) -> List[BaseTool]:
        """Every tool the chat agent may bind.

        A ``BuiltinRef`` in this list (or ``tools_for_session``'s) places one
        of core's builtin tools there; core fills it in when the client
        enables the builtin, and drops it otherwise.
        """
        ...

    def tools_for_session(
        self,
        tenant_id: str,
        persona: Optional[str] = None,
        provider_user_id: Optional[str] = None,
    ) -> List[BaseTool]:
        """The tools for one rep's session (persona / tier scoping).

        ``persona`` is whatever the caller already knows — some tenants resolve a
        persona code from their selected-user context. ``provider_user_id`` is the
        authenticated rep, offered so a tenant whose scoping needs more than a
        persona CODE can resolve it itself: a client's pre-call tier needs the persona
        AND the rep's sleeve, which only a ``persona_mapping`` lookup gives. Both
        are optional and default to None, so a provider that ignores them keeps
        the unfiltered tool set.
        """
        return self.tools(tenant_id)

    @abstractmethod
    def tool_by_name(self, tenant_id: str, tool_name: str) -> Optional[BaseTool]:
        """The tool a voice call names (voice may reach tools chat does not bind)."""
        ...

    @abstractmethod
    def tool_name(self, tool_id: str) -> Optional[str]:
        """The tool name for a voice route slug (``tool_id``), or None if unknown."""
        ...


# Chart tools a client may ship (they were Polaris HQ's only); never offered in
# chat. Polaris HQ itself is removed.
CHART_TOOLS_NOT_IN_CHAT = frozenset({"get_chart_schema", "plot_chart"})

# Tools whose output cannot reach the screen when the agent is answering for a
# voice call. ``get_analysis`` re-enters the agent with session_type="voice" and
# returns a plain string, so the table card (an SSE event on the session bus, not a
# LiveKit ui_action publish) would be drawn nowhere while the spoken answer shrank
# to a lead sentence. Voice calls the real render_table through its own tool path.
VOICE_SESSION_EXCLUDED_TOOLS = frozenset({"render_table"})


class NoClientTools(ToolProvider):
    """Core's default for a pack that registers no ``ToolProvider``: no tools
    of its own, so its sessions bind only the builtins its ``config.yaml``
    enables (e.g. a new client running on core's builtins alone)."""

    def tools(self, tenant_id: str) -> List[BaseTool]:
        return []

    def tool_by_name(self, tenant_id: str, tool_name: str) -> Optional[BaseTool]:
        return None

    def tool_name(self, tool_id: str) -> Optional[str]:
        return None


def tool_provider(tenant_id: str) -> ToolProvider:
    """The tenant's client's ``ToolProvider`` (its pack's registration), or
    ``NoClientTools`` when its pack registers none."""
    return client_extensions(tenant_id).get(ToolProvider, None) or NoClientTools()


def enabled_builtins() -> Mapping[str, BaseTool]:
    """The deployment's enabled builtin tools, by name (config order)."""
    from control_plane.agent.kernel import current_kernel

    return current_kernel().builtin_tools


def with_builtins(
    tools: list, placed: list, enabled: Optional[Mapping[str, BaseTool]] = None
) -> List[BaseTool]:
    """``tools`` (a client's list, possibly with ``BuiltinRef``s) with the
    ``enabled`` builtins (default: the deployment's): each ref replaced by its
    builtin (dropped when not enabled), and every enabled builtin the client's
    full list ``placed`` does not place put first, in config order."""
    if enabled is None:
        enabled = enabled_builtins()
    placed_names = {t.name for t in placed if isinstance(t, BuiltinRef)}
    resolved: List[BaseTool] = [
        tool for name, tool in enabled.items() if name not in placed_names
    ]
    for tool in tools:
        if isinstance(tool, BuiltinRef):
            if tool.name in enabled:
                resolved.append(enabled[tool.name])
        else:
            resolved.append(tool)
    return resolved


def client_tools(tenant_id: str) -> List[BaseTool]:
    """Every tool the client's chat agent may bind, builtins included."""
    tools = tool_provider(tenant_id).tools(tenant_id)
    return with_builtins(tools, tools)


def builtin_for_route(tool_id: str) -> Optional[BaseTool]:
    """The enabled builtin whose voice route slug is ``tool_id``, else None."""
    for tool in enabled_builtins().values():
        voice = getattr(tool.spec, "voice", None) if tool.spec else None
        if voice is not None and voice.endpoint_slug == tool_id:
            return tool
    return None


def route_tool_name(tenant_id: str, tool_id: str) -> Optional[str]:
    """The tool name for a voice route slug: an enabled builtin's, else the
    client's; None if unknown."""
    builtin = builtin_for_route(tool_id)
    if builtin is not None:
        return builtin.name
    return tool_provider(tenant_id).tool_name(tool_id)


def tool_by_name(tenant_id: str, tool_name: str) -> Optional[Any]:
    """The tool a voice call names: an enabled builtin, else the client's."""
    builtin = enabled_builtins().get(tool_name)
    if builtin is not None:
        return builtin
    return tool_provider(tenant_id).tool_by_name(tenant_id, tool_name)


def tools_for_session_type(tools: list, session_type: Optional[str]) -> list:
    """Drop the tools that cannot work for this session type (new list)."""
    if (session_type or "").lower() != "voice":
        return list(tools)
    return [t for t in tools if t.name not in VOICE_SESSION_EXCLUDED_TOOLS]


def session_tools(
    tenant_id: str,
    persona: Optional[str],
    provider_user_id: Optional[str],
    session_type: Optional[str],
) -> List[BaseTool]:
    """The tools one chat session binds, each with known needs."""
    provider = tool_provider(tenant_id)
    tools = provider.tools_for_session(
        tenant_id,
        persona=persona,
        # A client's pre-call tier may need the persona AND the rep's sleeve,
        # which only a persona_mapping lookup gives — and ``persona`` may be None
        # (no tenant selected-user context). Hand the provider the rep id so it
        # can resolve what it needs itself.
        provider_user_id=provider_user_id,
    )
    # Where the client places each builtin is in its full list (a tier's list
    # may leave one out); read only when a builtin is enabled.
    enabled = enabled_builtins()
    placed = provider.tools(tenant_id) if enabled else []
    tools = with_builtins(tools, placed, enabled)
    # The chart tools were Polaris HQ's only; every chat session goes without
    # them, as before (Polaris is removed).
    tools = [t for t in tools if t.name not in CHART_TOOLS_NOT_IN_CHAT]
    # A voice-only tool (core's ask_agent: a chat agent asking itself would loop).
    tools = [t for t in tools if getattr(t, "on_chat", True)]
    tools = tools_for_session_type(tools, session_type)
    for tool in tools:
        check_needs(tool)
    return tools


def document_sources(tenant_id: str, tools: list) -> frozenset:
    """Names of the tools whose results are numbered document sources: the
    session's and the rest of the client's chat tools, so a prior turn's
    documents keep counting when a tool is not bound this turn (the agent
    counted a fixed list of names)."""
    names = {t.name for t in tools if t.document_source}
    names |= {t.name for t in client_tools(tenant_id) if t.document_source}
    return frozenset(names)


__all__ = [
    "BuiltinRef",
    "CHART_TOOLS_NOT_IN_CHAT",
    "builtin_for_route",
    "client_tools",
    "enabled_builtins",
    "route_tool_name",
    "tool_by_name",
    "with_builtins",
    "document_sources",
    "NoClientTools",
    "ToolProvider",
    "VOICE_SESSION_EXCLUDED_TOOLS",
    "session_tools",
    "tool_provider",
    "tools_for_session_type",
]
