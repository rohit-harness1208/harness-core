"""The ``deep_agent`` runtime: LangChain's ``deepagents`` loop.

A client picks it with ``agent_runtime: deep_agent`` in its ``config.yaml``.
``deepagents.create_deep_agent`` builds a LangGraph agent with its own planning
and file tools around the turn's model, tools and system prompt; this plug
streams it the way the ``langgraph_agent`` runtime streams its graph (same
stream events, then ``RunFinished``).

The harness still runs every tool call: each ``BaseTool`` is handed to the deep
agent as a LangChain tool with the model-facing schema, whose call goes through
the chat ``ToolRunner`` (declared needs injected, ``requires`` checked, the
result card's ids and timestamp), so a tool's ``ToolMessage`` carries the same
``additional_kwargs`` (and the same post-run cards) as on the default runtime.
The ``conversation`` need is the turn's input conversation (the deep agent's
in-turn state is its own).

Skills: ``deepagents`` has its own skills support (``SkillsMiddleware``: a
skills section in the system prompt, and the model reads a skill's
``SKILL.md`` with its ``read_file`` tool). The session's skills (rendered for
the rep, ``SystemPrompt.skill_files``) are handed to it as files under
``/skills/`` in the agent's state, so core's own skills catalog is left out of
the prompt and the ``load_skill`` builtin is not bound here.

Add-ons: the kernel may hand the runtime add-ons (``AgentKernel.addons``; the
adaptive one, ``agent.adaptive``, when the client enables it). None by default, so
the turn is unchanged. Each turn the runtime calls ``await addon.begin_turn(context,
tools, runner, model, prompt)`` and gets a turn object back:

- ``middleware`` (deepagents middleware) and ``prompt`` (text appended to the system
  prompt) go into the agent;
- ``configure(config)`` returns the run config (a round budget, tracing tags);
- ``await start()`` and ``observe(item)`` return extra stream items: before the agent
  runs, and with each streamed item;
- ``await finish(messages)`` returns the last items of a run that ended normally and
  ``fail(error)`` those of one that raised; ``await close()`` is always called last.

When a turn sets ``recursion_limit``, a loop that runs past it ends with a closing
message (the answer so far is kept) instead of an exception.

``deepagents`` is imported when a turn starts, so a deployment on the default
runtime never loads it.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, AsyncIterator, Optional, Sequence

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    ToolMessage,
    messages_to_dict,
)
from langchain_core.tools import InjectedToolCallId, StructuredTool
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, create_model

from control_plane.agent.domain.errors import ModelBuildFailed
from control_plane.agent.runtime.base import AgentRuntime, RunFinished, RuntimeItem
from control_plane.agent.session.checkpoint import (
    CheckpointerFactory,
    memory_checkpointer,
)
from control_plane.agent.streaming import StreamFormatter
from control_plane.agent.tools.base import BaseTool
from control_plane.agent.tools.langchain import to_langchain
from control_plane.agent.tools.runner import ToolRunner
from control_plane.connectors.llm.tracing import apply_langfuse


def _create_deep_agent() -> Any:
    try:
        from deepagents import create_deep_agent
    except ImportError as error:  # pragma: no cover - the dependency is pinned
        raise RuntimeError(
            "agent_runtime 'deep_agent' needs the 'deepagents' package"
        ) from error
    return create_deep_agent


SKILLS_ROOT = "/skills/"
# The builtin the deep agent's own skills support replaces.
LOAD_SKILL = "load_skill"


def skill_state_files(skills: dict) -> dict:
    """``{name: SKILL.md text}`` as the deep agent's state files under
    ``/skills/<name>/SKILL.md``."""
    from deepagents.backends.utils import create_file_data

    return {
        f"{SKILLS_ROOT}{name}/SKILL.md": create_file_data(text)
        for name, text in skills.items()
    }


def _with_tool_call_id(schema: Any, name: str) -> Any:
    """``schema`` (the model-facing arguments) plus the injected call id."""
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return create_model(
            f"{name}_call",
            __base__=schema,
            tool_call_id=(Annotated[str, InjectedToolCallId], ...),
        )
    return create_model(
        f"{name}_call", tool_call_id=(Annotated[str, InjectedToolCallId], ...)
    )


class DeepAgent(AgentRuntime):
    """Runs a turn with ``deepagents.create_deep_agent``."""

    name = "deep_agent"

    def __init__(
        self,
        checkpointer: CheckpointerFactory = memory_checkpointer,
        runner: Optional[ToolRunner] = None,
        addons: Sequence[Any] = (),
    ) -> None:
        self.checkpointer = checkpointer
        self.runner = runner or ToolRunner()
        self.addons = tuple(addons)

    def harness_tool(self, tool: BaseTool, context: Any) -> StructuredTool:
        """``tool`` as the deep agent binds it; its call goes through the runner."""
        bound = to_langchain(tool)
        schema = getattr(bound, "tool_call_schema", None) or getattr(
            bound, "args_schema", None
        )
        runner = self.runner

        async def call(tool_call_id: str, **arguments: Any) -> Any:
            timing = {"log_timing": context.timer.step} if context.timer else {}
            (message,) = await runner.run_calls(
                [{"name": tool.name, "args": arguments, "id": tool_call_id}],
                list(context.messages),
                context,
                {tool.name: tool},
                **timing,
            )
            return message

        return StructuredTool.from_function(
            coroutine=call,
            name=tool.name,
            description=getattr(bound, "description", None) or tool.name,
            args_schema=_with_tool_call_id(schema, tool.name),
        )

    def run(
        self, model: Any, tools: list, prompt: Any, context: Any
    ) -> AsyncIterator[RuntimeItem]:
        return self._stream(model, tools, prompt, context)

    async def _stream(
        self, model: Any, tools: list, prompt: Any, context: Any
    ) -> AsyncIterator[RuntimeItem]:
        create_deep_agent = _create_deep_agent()
        skill_files = getattr(prompt, "skill_files", None)
        skills = skill_files() if callable(skill_files) else {}
        if skills:
            system_prompt = prompt.message(with_skills_catalog=False).content
            tools = [tool for tool in tools if tool.name != LOAD_SKILL]
        else:
            system_prompt = prompt.message().content
        try:
            chat_model = model.chat_model(prompt.for_model())
        except Exception as error:
            raise ModelBuildFailed(error) from error
        if context.timer is not None:
            context.timer.mark("first_openai_call")

        turns: list = []
        middleware: list = []
        for addon in self.addons:
            turn = await addon.begin_turn(context, tools, self.runner, model, prompt)
            turns.append(turn)
            middleware += turn.middleware
            if turn.prompt:
                system_prompt = f"{system_prompt}\n\n{turn.prompt}"
        agent = create_deep_agent(
            model=chat_model,
            tools=[self.harness_tool(tool, context) for tool in tools],
            system_prompt=system_prompt,
            middleware=middleware,
            checkpointer=self.checkpointer(),
            **({"skills": [SKILLS_ROOT]} if skills else {}),
        )
        config = context.run_config
        for turn in turns:
            config = turn.configure(config)
        stream_config = apply_langfuse(
            config,
            session_id=context.session_id,
            user_id=context.user_id,
            run_id=context.run_id,
            trace_name="harness-deep-agent",
            tags=["harness", context.tenant_id or "", context.source or ""],
            tenant_id=context.tenant_id,
        )
        formatter = StreamFormatter(context.run_id)
        inputs = {"messages": context.messages}
        if skills:
            inputs["files"] = skill_state_files(skills)
        try:
            for turn in turns:
                for item in await turn.start():
                    yield item
            # The agent's stream and whatever the add-ons produce beside it (a status line, a card that
            # just landed) come through one queue, so a side event is on the stream the moment it exists
            # and not on the next chunk the model happens to write.
            queue: asyncio.Queue = asyncio.Queue()
            for turn in turns:
                attach = getattr(turn, "attach", None)
                if attach is not None:
                    attach(queue)

            async def pump() -> None:
                try:
                    async for chunk in agent.astream(
                        inputs, stream_config, stream_mode="messages"
                    ):
                        await queue.put(("chunk", chunk))
                except (
                    BaseException
                ) as error:  # the loop below raises it where it always was
                    await queue.put(("error", error))
                    return
                await queue.put(("end", None))

            pumping = asyncio.create_task(pump())
            try:
                while True:
                    kind, payload = await queue.get()
                    if kind == "side":
                        for extra in payload:
                            yield extra
                    elif kind == "chunk":
                        event = formatter.format(payload[0])
                        if event is not None:
                            yield event
                            for turn in turns:
                                for extra in turn.observe(event):
                                    yield extra
                    elif kind == "error":
                        raise payload
                    else:
                        break
                while not queue.empty():  # side events that arrived with the last chunk
                    kind, payload = queue.get_nowait()
                    if kind == "side":
                        for extra in payload:
                            yield extra
            finally:
                pumping.cancel()
                for turn in turns:
                    attach = getattr(turn, "attach", None)
                    if attach is not None:
                        attach(None)  # what comes after is returned by ``finish``
            messages = list(agent.get_state(config).values["messages"])
            _stamp_run(messages, context.run_id)
            done = messages_to_dict(messages)
            for turn in turns:
                for extra in await turn.finish(done):
                    yield extra
            yield RunFinished(done)
        except GraphRecursionError:
            limit = next((t for t in turns if getattr(t, "max_rounds", None)), None)
            if limit is None:
                raise
            messages = list(agent.get_state(config).values["messages"])
            _stamp_run(messages, context.run_id)
            for item in _close_on_budget(
                messages, context.run_id, formatter, limit.max_rounds
            ):
                if isinstance(item, RunFinished):
                    for turn in turns:
                        for extra in await turn.finish(item.messages):
                            yield extra
                yield item
        except (GeneratorExit, asyncio.CancelledError):
            raise  # the consumer went away: nothing more to say
        except BaseException as error:
            for turn in turns:
                for extra in turn.fail(error):
                    yield extra
            raise
        finally:
            for turn in turns:
                await turn.close()


def _stamp_run(messages: list, run_id: Any) -> None:
    """Give the messages this run produced its run id (never history's).

    The model's own messages come back from the graph without one, and the conversation
    store keeps only the messages that carry the run's id. Without a stamp the assistant
    message that makes a tool call is dropped while its tool result (stamped by the
    harness) is kept, so the next turn's history holds a result with no call and the
    provider refuses it ("No tool call found for function call output"). Messages that
    already have an id (history, the budget message) are left as they are.
    """
    for message in messages:
        if not isinstance(message, (AIMessage, ToolMessage)):
            continue
        extras = message.additional_kwargs
        if extras.get("run_id") or extras.get("runId"):
            continue
        extras["run_id"] = run_id
        extras.setdefault("message_id", message.id or str(uuid.uuid4()))
        extras.setdefault(
            "timestamp", int(datetime.now(timezone.utc).timestamp() * 1000)
        )


def _close_on_budget(
    messages: list, run_id: Any, formatter: Any, max_rounds: int
) -> list[RuntimeItem]:
    """The end of a turn whose round budget ran out: every unanswered tool call gets an
    error result (the history stays valid), then a closing message."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    for message in list(messages):
        for pending in getattr(message, "tool_calls", None) or []:
            if pending["id"] not in answered:
                messages.append(
                    ToolMessage(
                        content=json.dumps(
                            {
                                "ok": False,
                                "error": {
                                    "code": "step_limit",
                                    "message": "not run: the step budget ended",
                                },
                            }
                        ),
                        name=pending["name"],
                        tool_call_id=pending["id"],
                        additional_kwargs={"run_id": run_id},
                    )
                )
    text = (
        "I stopped before finishing: this request used up its step budget "
        f"({max_rounds} model steps). What was done so far is kept. "
        "Tell me to continue, or ask for something narrower."
    )
    messages.append(AIMessage(content=text, additional_kwargs={"run_id": run_id}))
    items: list[RuntimeItem] = []
    event = formatter.format(AIMessageChunk(content=text, id=f"budget-{run_id}"))
    if event is not None:
        items.append(event)
    items.append(RunFinished(messages_to_dict(messages)))
    return items


__all__ = ["DeepAgent", "SKILLS_ROOT", "skill_state_files"]
