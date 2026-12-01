"""Tools: what they are (``BaseTool``), what they need (the injector), whose
they are (the client's ``ToolProvider``) and how they run (chat and voice)."""

from control_plane.agent.tools.base import CHAT, VOICE, BaseTool, Need
from control_plane.agent.tools.injector import ToolInjector
from control_plane.agent.tools.langchain import LangChainTool, to_langchain
from control_plane.agent.tools.registry import ToolProvider
from control_plane.agent.tools.spec import ToolSpec

__all__ = [
    "BaseTool",
    "CHAT",
    "LangChainTool",
    "Need",
    "ToolInjector",
    "ToolProvider",
    "ToolSpec",
    "VOICE",
    "to_langchain",
]
