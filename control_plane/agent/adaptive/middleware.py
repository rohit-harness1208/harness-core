"""The deepagents middleware of the adaptive add-on.

The deep agent is built with no adaptive tools of its own. This middleware gives it the
turn's ``ToolSource`` (the ``tool`` meta-tool and the tools the agent created):

- on every model call it binds the source's current tools, so a tool created in round N
  is native in round N+1 (the prototype measured 18/18 on its six scenarios, see
  ``adaptive-experiments/deepagents/REPORT.md``);
- it adds the prefetched catalog (``tool(op="list")``) to what the model is sent, so the
  model sees its existing tools and reuses them instead of writing a second one. Never
  stored;
- it runs every call to one of those tools through the harness's ``ToolRunner`` (declared
  needs injected, ``requires`` checked, the result card's ids): the LangChain tools only
  tell the model what exists, a call never reaches them. A call to a tool that does not
  exist (hallucinated, or just deleted) gets a JSON error the model can read.

It also carries two things the model path needs:

- the deployment's fast model (``model.fast``, opt-in) answers a round whose only job is
  to report what a created tool just returned (``reports_a_result``: read from the
  message structure alone, no wording);
- the guard-model screening of what enters a model call and what the model asks for after
  it (``screening.ModelPathScreen``, off unless the deployment turns hygiene on).

Nothing of the store, gate, sandbox, approvals or UI checks lives here: those are in the
toolbelt.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from control_plane.agent.adaptive.domain.capability import OpClass, op_class_of
from control_plane.agent.adaptive.exposure import FORGE_NAME, ToolSource
from control_plane.agent.adaptive.learning.tool import SKILL_NAME
from control_plane.agent.adaptive.presenter import PRESENT
from control_plane.agent.adaptive.screening import ModelPathScreen
from control_plane.agent.speculation import speculating
from control_plane.agent.tools.runner import ToolRunner

#: id of the prefetched catalog call (it never reaches the stored conversation)
PRELOAD_CALL_ID = "call_catalog_preload"

_UNSET: Any = object()


def unknown_tool_message(call: dict, run_id: Any) -> ToolMessage:
    """The result of a call to a tool that does not exist: an error the model can read,
    never a failed turn."""
    body = {
        "ok": False,
        "error": {
            "code": "unknown_tool",
            "message": f"there is no tool named {call['name']!r}",
            "hint": "see your tools with tool(op='list'); create what is missing "
            "with tool(op='create')",
        },
    }
    return ToolMessage(
        content=json.dumps(body),
        name=call["name"],
        tool_call_id=call["id"],
        additional_kwargs={"run_id": run_id},
    )


def reports_a_result(messages: list) -> bool:
    """True when the round's only job is to tell the user what the last tool step
    returned: the conversation ends with the results of plain calls of created tools
    (not the ``tool`` meta-tool, whose results steer the next step), every one of them
    a success. Read from message structure alone."""
    tail: list = []
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            break
        tail.append(message)
    if not tail:
        return False
    for message in tail:
        if message.name == "tool" or message.status == "error":
            return False
        text = message.content if isinstance(message.content, str) else ""
        if text.startswith('{"ok":false'):
            return False
    return True


class _WithoutFast:
    """The model with its ``fast`` variant hidden (it could not be built)."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.fast = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


#: the agent's own tools: what they return is bookkeeping, not data a card could show
META_TOOLS = frozenset({FORGE_NAME, SKILL_NAME, PRESENT})


def safe_to_speculate(tool: Any) -> bool:
    """A tool a not-yet-confirmed turn may run: one that declares it only reads, or one the
    agent wrote with no write capability. Everything else waits (fail closed)."""
    if getattr(tool, "read_only", False):
        return True
    version = getattr(tool, "version", None)
    if version is not None:
        return op_class_of(version.capability_set) is not OpClass.WRITE
    return False


class AdaptiveTools(AgentMiddleware):
    """Binds the tool source's tools each model call and runs each call by name."""

    def __init__(
        self,
        source: ToolSource,
        runner: ToolRunner,
        context: Any,
        *,
        model: Any = None,
        prompt: Any = None,
        hygiene: Any = None,
        results: Any = None,
        on_data: Any = None,
        on_activity: Any = None,
    ) -> None:
        self.source = source
        #: told what is happening, for the status line: ``("call", name)`` before a tool that may change
        #: something runs, ``("data", shape)`` when a lookup came back (never its values)
        self.on_activity = on_activity
        #: called with the conversation so far (and the result) when a data result was kept
        self.on_data = on_data
        #: the conversation's ``ResultBook`` when data by reference is on
        self.results = results
        self.runner = runner
        self.context = context
        self.model = model  # the deployment's ``AgentModel`` (history, ``fast``)
        self.prompt = prompt
        self._fast_chat: Any = None
        self._screen = (
            ModelPathScreen(hygiene)
            if hygiene is not None and hygiene.screening
            else None
        )
        self._token: Any = object()
        self._tools: dict[str, Any] = {}
        self._schemas: dict[str, Any] = {}
        self._catalog: Any = _UNSET

    async def _current(self) -> dict[str, Any]:
        snapshot = await self.source.snapshot()
        if snapshot.token != self._token:
            self._token = snapshot.token
            self._tools = {tool.name: tool for tool in snapshot.tools}
            self._schemas = {tool.name: tool.as_langchain() for tool in snapshot.tools}
        return self._tools

    async def _with_catalog(self, messages: list) -> list:
        """The catalog, prefetched once per turn and shown as the call and result the
        model would otherwise spend its first round on, right after this turn's human
        message."""
        if self._catalog is _UNSET:
            try:
                preload = getattr(self.source, "preload", None)
                self._catalog = await preload() if preload else None
            except Exception:  # a prefetch is an optimisation, never a failure
                self._catalog = None
        if not self._catalog:
            return messages
        at = max(
            (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
            default=-1,
        )
        call = AIMessage(
            content="",
            tool_calls=[
                {"name": "tool", "args": {"op": "list"}, "id": PRELOAD_CALL_ID}
            ],
        )
        reply = ToolMessage(
            content=self._catalog, name="tool", tool_call_id=PRELOAD_CALL_ID
        )
        return [*messages[: at + 1], call, reply, *messages[at + 1 :]]

    def _fast(self, request: Any, messages: list) -> Any:
        """The fast model for a round that only reports a result, when the deployment
        has one; the main model otherwise (also when the fast one cannot be built)."""
        fast = getattr(self.model, "fast", None)
        if fast is None or not reports_a_result(messages):
            return request
        if self._fast_chat is None:
            try:
                self._fast_chat = fast.chat_model(self.prompt.for_model())
            except Exception:  # no fast model: the main one answers
                self.model = _WithoutFast(self.model)
                return request
        return request.override(model=self._fast_chat)

    def _stamp(self, message: AIMessage) -> AIMessage:
        message.additional_kwargs.setdefault("run_id", self.context.run_id)
        message.additional_kwargs.setdefault("message_id", str(uuid.uuid4()))
        message.additional_kwargs.setdefault(
            "timestamp", int(datetime.now(timezone.utc).timestamp() * 1000)
        )
        return message

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        await self._current()
        screen = self._screen
        messages = list(request.messages)
        round_ = screen.start(messages) if screen is not None else None
        try:
            if round_ is not None:
                await screen.settle(round_, "inline")
                if round_.blocked:  # a blocked message: no model call at all
                    refusal = screen.refusal(round_.blocked)
                    return ModelResponse(result=[self._stamp(refusal)])
            sent = ModelPathScreen.apply_withheld(messages, round_)
            sent = await self._with_catalog(sent)
            if self.model is not None:
                sent = self.model.history(sent)
            have = {getattr(tool, "name", None) for tool in request.tools}
            extra = [tool for name, tool in self._schemas.items() if name not in have]
            call = request.override(tools=[*request.tools, *extra], messages=sent)
            response = await handler(self._fast(call, messages))
            if round_ is not None:
                await screen.settle(round_, "parallel")
                if round_.blocked:  # the model's tool calls are not run
                    answer = response.result[-1] if response.result else None
                    return ModelResponse(
                        result=[screen.refusal(round_.blocked, answer)]
                    )
            return response
        finally:
            if screen is not None:
                screen.discard(round_)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        call = request.tool_call
        tool = (await self._current()).get(call["name"])
        speculation = speculating()
        if speculation is not None and not speculation.adopted:
            # a turn started before the question is final changes nothing until it is
            if tool is not None and not safe_to_speculate(tool):
                await speculation.hold()
        if tool is None:
            if request.tool is not None:  # one of deepagents' own (files, planning)
                return await handler(request)
            return unknown_tool_message(call, self.context.run_id)
        activity = getattr(self, "on_activity", None)
        if (
            activity is not None
            and tool.name not in META_TOOLS
            and not safe_to_speculate(tool)
        ):
            name = tool.name.replace("_", " ").replace("-", " ")
            activity("call", " ".join(name.split()))
        timer = self.context.timer
        timing = {"log_timing": timer.step} if timer is not None else {}
        (message,) = await self.runner.run_calls(
            [call],
            list(request.state["messages"]),
            self.context,
            {tool.name: tool},
            **timing,
        )
        if self.results is not None and call["name"] not in META_TOOLS:
            # any tool's JSON result can be shown by a card (the agent's own meta tools aside)
            if self._with_handle(call["name"], message):
                if getattr(self, "on_data", None) is not None:
                    # new data for this turn: whoever builds cards beside the answer can start now
                    self.on_data([*request.state["messages"], message])
                if activity is not None:
                    handle = self.results.items()[-1][0]
                    shape = self.results.note(handle).split(": ", 1)[-1].rstrip("]")
                    activity("data", shape)
        return message

    def _with_handle(self, name: str, message: Any) -> bool:
        """Keep a data tool's JSON result under a handle and tell the model the handle; True when kept."""
        if not isinstance(message, ToolMessage):
            return False
        handle = self.results.add(name, message.content)
        if handle is None:
            return False
        note = "\n" + self.results.note(handle)
        if isinstance(message.content, str):
            message.content += note
        elif isinstance(message.content, list):
            message.content = [*message.content, {"type": "text", "text": note}]
        return True


__all__ = [
    "AdaptiveTools",
    "PRELOAD_CALL_ID",
    "reports_a_result",
    "unknown_tool_message",
]
