"""Fill in what a tool needs from the session before it runs.

Each tool declares the session values it needs (``BaseTool.needs`` on chat,
``voice_needs`` on voice) by argument name. The injector looks those values
up and writes them into the call's arguments, so the model never supplies the
rep, tenant or persona itself.

Replaces the agent's per-tool-name chain (``libs/workflow/agent.py``
``_tool_node``: ``if tool_name == "python_executor": ...``) and each client's
voice ``build_tool_args``: the same values, now named by each tool's
declaration in its client pack. The chat values are the agent's own fields,
as that chain read them; the voice values come from the VAPI metadata, as the
packs' ``build_tool_args`` read them.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from control_plane.agent.domain.errors import UnknownToolNeed
from control_plane.agent.tools.base import CHAT, VOICE, BaseTool, Need
from control_plane.agent.tools.location import coords_from_metadata

KNOWN_NEEDS = frozenset(Need)

#: Arguments with this prefix are reserved for the injector (an agent-made
#: tool names its needs ``_ctx_<need>``). A model-supplied one is dropped
#: before the needs are filled, on every channel, so the model can not spoof
#: identity where a value is missing (voice has no tenant value) or a tool
#: declares no need on that channel.
INJECTED_ARG_PREFIX = "_ctx_"


def check_needs(tool: BaseTool) -> None:
    """Raise ``UnknownToolNeed`` when ``tool`` declares a need nobody fills."""
    declared = [
        *tool.needs.values(),
        *tool.voice_needs.values(),
        *tool.requires.keys(),
    ]
    for need in declared:
        if need not in KNOWN_NEEDS:
            raise UnknownToolNeed(tool.name, need)


def chat_values(context: Any, conversation: Optional[list] = None) -> dict[str, Any]:
    """The chat session's values, from the turn's ``AgentContext``.

    Every chat need is present (``None`` when unknown), as the old chain set
    each argument whatever its value.
    """
    latitude, longitude = coords_from_metadata(context.session_metadata)
    values: dict[str, Any] = {
        Need.USER: context.user_id,
        Need.SELECTED_REP: context.provider_user_id,
        Need.TENANT: context.tenant_id,
        Need.PERSONA: context.persona,
        Need.USER_EMAIL: context.user_email,
        Need.SOURCE: context.source,
        Need.LATITUDE: latitude,
        Need.LONGITUDE: longitude,
    }
    if conversation is not None:
        values[Need.CONVERSATION] = {"messages": conversation}
    return values


def voice_values(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """A voice call's values, from its VAPI assistant metadata.

    Only what the voice tool-args builders read: the rep (``tamUserId``, or
    ``tam_user_id``), the session and the rep's location; and the account and
    persona (``userId``, ``persona``) for core's ``ask_agent``. A need missing
    here is not filled (the tool keeps its own default).
    """
    latitude, longitude = coords_from_metadata(dict(metadata))
    return {
        Need.SELECTED_REP: metadata.get("tamUserId") or metadata.get("tam_user_id"),
        Need.SESSION: metadata.get("sessionId"),
        Need.USER: metadata.get("userId"),
        Need.PERSONA: metadata.get("persona"),
        Need.LATITUDE: latitude,
        Need.LONGITUDE: longitude,
    }


class ToolInjector:
    """Fills each declared need into a call's arguments."""

    def fill(
        self,
        tool: BaseTool,
        args: Mapping[str, Any],
        values: Mapping[str, Any],
        channel: str = CHAT,
    ) -> dict[str, Any]:
        """``args`` (copied) with every need of ``tool`` on ``channel`` that
        ``values`` has set; raises ``UnknownToolNeed`` for an unknown need."""
        filled = {
            key: value
            for key, value in args.items()
            if not str(key).startswith(INJECTED_ARG_PREFIX)
        }
        for argument, need in tool.needs_for(channel).items():
            if need not in KNOWN_NEEDS:
                raise UnknownToolNeed(tool.name, need)
            if need in values:
                filled[argument] = values[need]
        return filled

    def voice_args(
        self, tool: BaseTool, arguments: Mapping[str, Any], metadata: Mapping[str, Any]
    ) -> dict[str, Any]:
        """A voice call's arguments: the tool's ``voice_arguments`` of what the
        model sent, with its voice needs filled from the VAPI metadata."""
        return self.fill(
            tool,
            tool.voice_arguments(dict(arguments), dict(metadata)),
            voice_values(metadata),
            VOICE,
        )

    def refusal(self, tool: BaseTool, values: Mapping[str, Any]) -> Optional[str]:
        """The text a chat call gets instead of running when a required need is
        empty (e.g. no rep for a data tool); None when the call may run."""
        for need, text in tool.requires.items():
            if need not in KNOWN_NEEDS:
                raise UnknownToolNeed(tool.name, need)
            if not values.get(need):
                return text
        return None


__all__ = [
    "INJECTED_ARG_PREFIX",
    "KNOWN_NEEDS",
    "ToolInjector",
    "chat_values",
    "check_needs",
    "voice_values",
]
