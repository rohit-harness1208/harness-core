"""What a tool is to the agent harness.

A tool says what it is called, what the model is told (``spec``), and what it
needs from the session that the model cannot supply (``needs``): the rep, the
tenant, the persona, the rep's location, ... The injector fills those in
before the tool runs, so core never branches on a tool's name. A client pack
hands its tools to core through its ``ToolProvider``
(``agent.tools.registry``); LangChain tools are wrapped with
``LangChainTool`` (``agent.tools.langchain``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any, Mapping, Optional

from control_plane.agent.tools.spec import ToolSpec

CHAT = "chat"
VOICE = "voice"


class Need(StrEnum):
    """Session values a tool can ask the harness to inject."""

    #: The signed-in account (the Cognito sub; voice: ``userId``).
    USER = "user"
    #: The rep the session is for (``provider_user_id``; voice: ``tamUserId``).
    SELECTED_REP = "selected_rep"
    #: The data tenant. Chat only.
    TENANT = "tenant"
    #: The selected rep's persona (voice: the call's ``persona``).
    PERSONA = "persona"
    #: The signed-in user's email. Chat only.
    USER_EMAIL = "user_email"
    #: The session's source (e.g. ``chat``). Chat only.
    SOURCE = "source"
    #: The session id. Voice only.
    SESSION = "session"
    #: ``{"messages": [...]}``: the conversation so far, this turn included. Chat only.
    CONVERSATION = "conversation"
    #: The rep's device/map location (validated, else None).
    LATITUDE = "latitude"
    LONGITUDE = "longitude"


class BaseTool(ABC):
    """One tool the agent can call.

    - ``needs``: on chat, tool argument -> the ``Need`` that fills it.
    - ``voice_needs``: the same for a voice (VAPI / voice-vendor) tool call.
    - ``requires``: needs that must be set for a chat call to run, each with
      the text the model gets instead when one is empty.
    - ``document_source``: the tool returns numbered document sources
      (``tool_details``); it is given ``start_source_id`` so numbering
      continues across the session's calls.
    - ``on_chat``: False for a tool a chat session never binds (voice only).
    - ``read_only`` (an optional attribute, not part of the public signature): set it True
      on a tool that only reads, computes or draws, so a speculative turn may run it before
      the question is confirmed. Anything not declared waits (``agent.speculation``).
    - ``voice_arguments``: shapes the arguments a voice call sends (defaults,
      renames, dropped keys) before the voice needs are filled.
    """

    name: str
    spec: Optional[ToolSpec] = None
    needs: Mapping[str, str] = {}
    voice_needs: Mapping[str, str] = {}
    requires: Mapping[str, str] = {}
    document_source: bool = False
    on_chat: bool = True

    def needs_for(self, channel: str) -> Mapping[str, str]:
        return self.voice_needs if channel == VOICE else self.needs

    def voice_arguments(
        self, arguments: dict[str, Any], metadata: dict[str, Any]
    ) -> dict[str, Any]:
        """The arguments a voice call passes on; the model's own by default."""
        del metadata
        return dict(arguments)

    @abstractmethod
    async def run(self, args: dict[str, Any], config: Any = None) -> Any:
        """Run with filled-in ``args``; returns ``{"context", "extra_kwargs"}``."""
        ...

    def as_langchain(self) -> Any:
        """The LangChain tool the model is bound to (schema and description)."""
        from control_plane.agent.tools.langchain import to_langchain

        return to_langchain(self)


__all__ = ["BaseTool", "CHAT", "Need", "VOICE"]
