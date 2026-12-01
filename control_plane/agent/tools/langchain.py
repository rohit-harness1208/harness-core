"""LangChain on either side of a ``BaseTool``.

- ``LangChainTool`` wraps a LangChain tool (``@tool``) as a ``BaseTool``, with
  its declarations (needs, voice needs, ...). The model is bound to the
  wrapped tool itself, so its schema and description reach the model unchanged.
- ``to_langchain`` gives the LangChain tool a ``BaseTool`` is bound as: the
  wrapped one, or a ``StructuredTool`` built from the tool's ``spec``.
- ``callable_langchain_tool`` gives a LangChain tool whose call goes through
  a caller-supplied function (the deep-agent runtime runs tools this way, so
  the harness still injects and records each call).
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Mapping, Optional

from langchain_core.tools import BaseTool as LangChainBaseTool
from langchain_core.tools import StructuredTool

from control_plane.agent.tools.base import BaseTool
from control_plane.agent.tools.spec import ToolSpec

VoiceArguments = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]


class LangChainTool(BaseTool):
    """A LangChain tool with the harness's declarations."""

    def __init__(
        self,
        tool: Any,
        *,
        needs: Optional[Mapping[str, str]] = None,
        voice_needs: Optional[Mapping[str, str]] = None,
        requires: Optional[Mapping[str, str]] = None,
        document_source: bool = False,
        voice_arguments: Optional[VoiceArguments] = None,
        spec: Optional[ToolSpec] = None,
    ) -> None:
        self.tool = tool
        self.name = tool.name
        self.needs = dict(needs or {})
        self.voice_needs = dict(voice_needs or {})
        self.requires = dict(requires or {})
        self.document_source = document_source
        self.spec = spec
        self._voice_arguments = voice_arguments

    @property
    def description(self) -> str:
        return getattr(self.tool, "description", "")

    def voice_arguments(
        self, arguments: dict[str, Any], metadata: dict[str, Any]
    ) -> dict[str, Any]:
        if self._voice_arguments is None:
            return dict(arguments)
        return self._voice_arguments(arguments, metadata)

    async def run(self, args: dict[str, Any], config: Any = None) -> Any:
        # Chat calls the tool without a config, as the old tool node did.
        if config is None:
            return await self.tool.ainvoke(args)
        return await self.tool.ainvoke(args, config=config)

    def as_langchain(self) -> Any:
        return self.tool

    def __repr__(self) -> str:
        return f"LangChainTool({self.name!r})"


def to_langchain(tool: BaseTool) -> Any:
    """The LangChain tool ``tool`` is bound as."""
    if isinstance(tool, LangChainTool):
        return tool.tool
    if isinstance(tool, LangChainBaseTool):
        return tool
    spec = tool.spec or ToolSpec(name=tool.name)

    async def call(**kwargs: Any) -> Any:
        return await tool.run(kwargs)

    return StructuredTool.from_function(
        coroutine=call,
        name=tool.name,
        description=spec.chat_description or tool.name,
        args_schema=spec.args_schema,
        infer_schema=spec.args_schema is None,
    )


def callable_langchain_tool(
    tool: BaseTool, call: Callable[[dict[str, Any]], Awaitable[Any]]
) -> StructuredTool:
    """A LangChain tool with ``tool``'s model-facing schema whose call is
    ``call(arguments)``: the arguments the model sent, nothing injected."""
    bound = to_langchain(tool)
    schema = getattr(bound, "tool_call_schema", None) or getattr(
        bound, "args_schema", None
    )

    async def invoke(**kwargs: Any) -> Any:
        return await call(kwargs)

    return StructuredTool.from_function(
        coroutine=invoke,
        name=tool.name,
        description=getattr(bound, "description", None) or tool.name,
        args_schema=schema,
        infer_schema=schema is None,
    )


__all__ = ["LangChainTool", "callable_langchain_tool", "to_langchain"]
