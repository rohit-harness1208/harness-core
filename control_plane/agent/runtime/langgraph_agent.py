"""The LangGraph agent loop: call the model, run its tool calls, repeat.

Copied from ``libs/workflow/agent.py`` (``HarnessAgent``: ``_build_graph``,
``_should_continue``, ``_call_model``, ``_tool_node`` and the streaming loop of
``run_with_streaming``). Changes:

- The loop is the ``langgraph_agent`` runtime plug (``AgentRuntime``); one
  ``LangGraphRun`` per turn holds what the agent instance held for its run.
- What was carved out lives beside it: the context, persona and prompt
  (``agent.context``), the tools' arguments and results (``agent.tools``:
  injector and runner, no per-tool-name chain), the stream events
  (``agent.streaming``), the model and its Azure quirks
  (``connectors.llm.AgentModel``), the post-run events and error reporting
  (``agent.orchestration``), the timing lines (``runtime.base.TurnTimer``).
- The graph's checkpointer comes from the kernel (``memory``: a new
  ``InMemorySaver`` per turn, as before).

Earlier changes, kept: the model goes through the LLM gateway (use case
``pre_call_agent``), built on the first model call (after the prompt it is
traced with); Polaris HQ is gone; Settings instead of env reads; tracing
through ``connectors.llm.tracing``.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Optional

from langchain_core.messages import messages_to_dict
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from libs.data_models.workflow.workflow_models import AgentState

from control_plane.agent.context.builder import prompt_cache_key
from control_plane.agent.domain.errors import ModelBuildFailed
from control_plane.agent.runtime.base import (
    AgentRuntime,
    RunFinished,
    RuntimeItem,
    TurnTimer,
)
from control_plane.agent.session.checkpoint import (
    CheckpointerFactory,
    memory_checkpointer,
)
from control_plane.agent.streaming import StreamFormatter
from control_plane.agent.tools.runner import ToolRunner
from control_plane.connectors.llm.tracing import apply_langfuse


class LangGraphRun:
    """One turn of the LangGraph loop."""

    def __init__(
        self,
        model: Any,
        tools: list,
        prompt: Any,
        context: Any,
        *,
        checkpointer: CheckpointerFactory = memory_checkpointer,
        runner: Optional[ToolRunner] = None,
    ) -> None:
        self.model = model
        self.tools = list(tools)
        self.tools_by_name = {tool.name: tool for tool in self.tools}
        self.prompt = prompt
        self.context = context
        self.runner = runner or ToolRunner()
        self.timer = context.timer if context.timer is not None else TurnTimer(context)
        self.formatter = StreamFormatter(context.run_id)
        # The bound model, built on the first ``_call_model``.
        self.bound_model = None
        self.config = context.run_config
        self.graph = self._build_graph(checkpointer)

    def _build_graph(self, checkpointer: CheckpointerFactory):
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("agent", self._call_model)
        workflow.add_node("tools", self._tool_node)

        # Set entry point
        workflow.set_entry_point("agent")

        # Add conditional edges
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",
                "end": END,
            },
        )

        # Add normal edge
        workflow.add_edge("tools", "agent")
        return workflow.compile(checkpointer=checkpointer())

    async def _should_continue(self, state: AgentState):
        messages = state["messages"]
        last_message = messages[-1]
        # If there is no function call, then we finish
        if not last_message.tool_calls:
            return "end"
        # Otherwise if there is, we continue
        else:
            return "continue"

    def _bind(self) -> Any:
        """The tool-bound model (built once per run)."""
        if self.bound_model is None:
            try:
                self.bound_model = self.model.build(
                    self.prompt.for_model(),
                    [tool.as_langchain() for tool in self.tools],
                )
            except Exception as error:
                raise ModelBuildFailed(error) from error
        return self.bound_model

    def _pick(self, messages: list) -> tuple[Any, Any]:
        """``(bound model, model)`` for this round (a hook: a runtime may route
        some rounds to another model)."""
        return self._bind(), self.model

    async def _history(self, messages: list, model: Any = None) -> list:
        """The conversation as the model is sent it (a hook: a runtime may add
        context that is not part of the stored conversation)."""
        return (model or self.model).history(messages)

    async def _call_model(self, state: AgentState, config: RunnableConfig):
        """Call the model"""
        prompt_start = time.perf_counter()
        system_prompt = self.prompt.message()
        self.timer.step(
            "build_system_prompt",
            prompt_start,
            size=len(system_prompt.content or ""),
        )
        model, chosen = self._pick(state["messages"])
        model_start = time.perf_counter()
        # Mark 1: server receive -> first OpenAI call. First-write-wins, so on a
        # multi-round-trip turn only the first (pre-tool) model call is captured —
        # exactly the "how long before we reach OpenAI" number we want.
        self.timer.mark("first_openai_call")
        cache_kwargs = chosen.request_kwargs(prompt_cache_key(self.context))
        history = await self._history(state["messages"], chosen)
        response = await model.ainvoke(
            [system_prompt] + history,
            config,
            **cache_kwargs,
        )
        self.timer.step("model_ainvoke", model_start)

        # AzureChatOpenAI may not populate response_metadata["id"] like ChatOpenAI does.
        # Backfill it so the frontend sees a consistent structure regardless of provider.
        meta = getattr(response, "response_metadata", None)
        if isinstance(meta, dict) and "id" not in meta:
            raw = response.id or ""
            meta["id"] = raw if not raw.startswith("lc_run-") else str(uuid.uuid4())

        # Check if response already has run_id in additional_kwargs
        run_id = self.context.run_id
        existing_run_id = response.additional_kwargs.get(
            "runId"
        ) or response.additional_kwargs.get("run_id")
        if not existing_run_id and run_id:
            response.additional_kwargs["run_id"] = run_id
        if "message_id" not in response.additional_kwargs:
            # Prefer the actual API response ID from metadata (resp_xxx / chatcmpl-xxx).
            # AzureChatOpenAI returns a LangChain-internal lc_run- ID — fall back to UUID.
            api_id = meta.get("id") if isinstance(meta, dict) else None
            raw_id = api_id or response.id or ""
            msg_id = raw_id if not raw_id.startswith("lc_run-") else str(uuid.uuid4())
            response.additional_kwargs["message_id"] = msg_id
        response.additional_kwargs.setdefault(
            "timestamp", int(datetime.now(timezone.utc).timestamp() * 1000)
        )

        return {"messages": [response]}

    async def _tool_node(self, state: AgentState):
        """Call the tools"""
        total_start = time.perf_counter()
        outputs = await self.runner.run_calls(
            state["messages"][-1].tool_calls,
            state["messages"],
            self.context,
            self.tools_by_name,
            log_timing=self.timer.step,
        )
        self.timer.step("tool_node_total", total_start, size=len(outputs))
        return {"messages": outputs}

    async def stream(self) -> AsyncIterator[RuntimeItem]:
        """The turn's events, then ``RunFinished``."""
        context = self.context
        stream_config = apply_langfuse(
            self.config,
            session_id=context.session_id,
            user_id=context.user_id,
            run_id=context.run_id,
            trace_name="harness-agent",
            tags=["harness", context.tenant_id or "", context.source or ""],
            tenant_id=context.tenant_id,
        )
        async for message_chunk, _ in self.graph.astream(
            {"messages": context.messages}, stream_config, stream_mode="messages"
        ):
            # Format as streaming event; skip what shouldn't be emitted (None)
            event = self.formatter.format(message_chunk)
            if event is None:
                continue
            yield event

        # Get the final response and raw state
        snap = self.graph.get_state(self.config)
        yield RunFinished(messages_to_dict(snap.values["messages"]))


class LangGraphAgent(AgentRuntime):
    """The default runtime: the old agent's LangGraph loop."""

    name = "langgraph_agent"

    def __init__(self, checkpointer: CheckpointerFactory = memory_checkpointer):
        self.checkpointer = checkpointer

    def start(self, model: Any, tools: list, prompt: Any, context: Any) -> LangGraphRun:
        """The turn's run (its graph built)."""
        return LangGraphRun(
            model, tools, prompt, context, checkpointer=self.checkpointer
        )

    def run(
        self, model: Any, tools: list, prompt: Any, context: Any
    ) -> AsyncIterator[RuntimeItem]:
        return self.start(model, tools, prompt, context).stream()


__all__ = ["LangGraphAgent", "LangGraphRun"]
