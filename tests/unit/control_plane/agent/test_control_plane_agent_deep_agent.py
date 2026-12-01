"""The ``deep_agent`` runtime with a fake chat model (no network).

The deep agent (``deepagents.create_deep_agent``) calls the fake model, which
asks for one harness tool and then answers; the tool runs through the harness's
runner (its declared needs injected, its result card kept), and the turn streams
the same events as the default runtime, then ``RunFinished``.
"""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import InjectedToolArg, tool
from typing_extensions import Annotated

from control_plane.agent.context.builder import build_context
from control_plane.agent.domain.errors import ModelBuildFailed
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.kernel import AgentKernel
from control_plane.agent.runtime.base import RunFinished, TurnTimer
from control_plane.agent.runtime.deep_agent import DeepAgent
from control_plane.agent.tools.base import Need
from control_plane.agent.tools.langchain import LangChainTool
from control_plane.prompts.base import RenderedPrompt


class _FakeModel(GenericFakeChatModel):
    """A fake chat model the deep agent can bind tools to."""

    def bind_tools(self, tools, **kwargs):
        return self


class _Prompt:
    def message(self):
        return SystemMessage("You are the test agent.")

    def for_model(self):
        return RenderedPrompt(text="You are the test agent.", variant="test")


class _Model:
    """The turn's ``AgentModel`` stand-in: hands out the fake chat model."""

    def __init__(self, chat=None, error=None):
        self.chat = chat
        self.error = error
        self.prompts = []

    def chat_model(self, prompt):
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.chat


CALLS: list = []


@tool
async def lookup_hcp(name: str, user_id: Annotated[str, InjectedToolArg] = None):
    """Look up an HCP by name."""
    CALLS.append({"name": name, "user_id": user_id})
    return {"context": "Dr Smith, cardiology", "extra_kwargs": {"x": 1}}


def _context():
    ctx = build_context(
        RunRequest(
            message=None,
            tenant_id="acme",
            session_id="s1",
            run_id="r1",
            provider_user_id="rep-1",
        )
    )
    ctx.messages = [HumanMessage("Who is Dr Smith?", id="h1")]
    ctx.timer = TurnTimer(ctx)
    return ctx


@pytest.mark.asyncio
async def test_a_turn_with_a_tool_call_and_an_answer():
    chat = _FakeModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "lookup_hcp", "args": {"name": "Smith"}, "id": "c1"}
                    ],
                ),
                AIMessage(content="Dr Smith is a cardiologist."),
            ]
        ),
        # The fake streams content only; whole messages carry the tool call.
        disable_streaming=True,
    )
    CALLS.clear()
    harness_tool = LangChainTool(lookup_hcp, needs={"user_id": Need.SELECTED_REP})
    ctx = _context()
    model = _Model(chat)

    items = [
        item async for item in DeepAgent().run(model, [harness_tool], _Prompt(), ctx)
    ]

    *events, finished = items
    assert isinstance(finished, RunFinished)
    assert model.prompts == [_Prompt().for_model()]
    # The tool ran through the harness: the rep injected, the card kept.
    assert CALLS == [{"name": "Smith", "user_id": "rep-1"}]
    tool_messages = [m for m in finished.messages if m["type"] == "tool"]
    assert tool_messages[0]["data"]["content"] == "Dr Smith, cardiology"
    kwargs = tool_messages[0]["data"]["additional_kwargs"]
    assert kwargs["x"] == 1 and kwargs["run_id"] == "r1"
    # The answer is the last AI message, and it was streamed.
    assert finished.messages[-1]["type"] == "ai"
    assert finished.messages[0]["data"]["content"] == "Who is Dr Smith?"
    assert all(e["run_id"] == "r1" for e in events)
    assert "tool_result" in {e["event_type"] for e in events}


def test_the_model_sees_the_harness_tool_s_model_facing_schema():
    harness_tool = LangChainTool(lookup_hcp)
    lc = DeepAgent().harness_tool(harness_tool, _context())
    assert lc.name == "lookup_hcp"
    assert set(lc.tool_call_schema.model_json_schema()["properties"]) == {"name"}


@pytest.mark.asyncio
async def test_a_model_that_cannot_be_built_is_reported_as_such():
    model = _Model(error=RuntimeError("no key"))
    with pytest.raises(ModelBuildFailed) as failed:
        async for _ in DeepAgent().run(model, [], _Prompt(), _context()):
            pass
    assert str(failed.value.original) == "no key"


def test_the_kernel_runs_it_when_the_config_names_it():
    from control_plane.tenancy.services.client_config import load_client_config

    config = load_client_config("clienta").model_copy(
        update={"agent_runtime": "deep_agent"}
    )
    kernel = AgentKernel.from_config(config)
    assert isinstance(kernel.check().runtime, DeepAgent)


def _tool_turn_chat():
    return _FakeModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "lookup_hcp", "args": {"name": "Smith"}, "id": "c1"}
                    ],
                ),
                AIMessage(content="Dr Smith is a cardiologist."),
            ]
        ),
        disable_streaming=True,
    )


async def _finished_messages(context):
    harness_tool = LangChainTool(lookup_hcp, needs={"user_id": Need.SELECTED_REP})
    items = [
        item
        async for item in DeepAgent().run(
            _Model(_tool_turn_chat()), [harness_tool], _Prompt(), context
        )
    ]
    return items[-1].messages


def _kept_by_the_store(messages, run_id):
    """What the conversation store saves for a run: only the messages carrying its id
    (``chat_turn._update_run``)."""
    return [
        m
        for m in messages
        if (m["data"].get("additional_kwargs") or {}).get("run_id") == run_id
    ]


@pytest.mark.asyncio
async def test_every_message_a_run_produces_carries_its_run_id_and_history_is_untouched():
    ctx = _context()
    history = AIMessage(
        content="Earlier answer.", id="old", additional_kwargs={"run_id": "r0"}
    )
    ctx.messages = [history, *ctx.messages]
    messages = await _finished_messages(ctx)
    produced = [
        m for m in messages if m["type"] in ("ai", "tool") and m["data"]["id"] != "old"
    ]
    assert len(produced) == 3  # the tool-call message, its result, the answer
    for m in produced:
        extras = m["data"]["additional_kwargs"]
        assert extras["run_id"] == "r1" and extras["message_id"] and extras["timestamp"]
    assert (
        next(m for m in messages if m["data"]["id"] == "old")["data"][
            "additional_kwargs"
        ]["run_id"]
        == "r0"
    )


@pytest.mark.asyncio
async def test_a_tool_result_never_outlives_the_message_that_called_it_in_the_store():
    """The follow-up turn replays what the store kept; a result without its call is
    refused by the provider ("No tool call found for function call output")."""
    messages = _kept_by_the_store(await _finished_messages(_context()), "r1")
    called = {
        call["id"]
        for m in messages
        if m["type"] == "ai"
        for call in m["data"].get("tool_calls") or []
    }
    results = [m["data"]["tool_call_id"] for m in messages if m["type"] == "tool"]
    assert results and set(results) <= called


class _SideTurn:
    """An add-on turn that produces an event beside the agent's stream, the moment it is attached."""

    middleware: list = []
    prompt = ""

    def __init__(self):
        self.queue = "never attached"
        self.attached = []

    def configure(self, config):
        return config

    def attach(self, queue):
        self.attached.append(queue)
        self.queue = queue
        if queue is not None:
            queue.put_nowait(
                (
                    "side",
                    [{"event_type": "adaptive_status", "text": "Looking things up"}],
                )
            )

    async def start(self):
        return []

    def observe(self, event):
        return []

    async def finish(self, messages):
        return []

    def fail(self, error):
        return []

    async def close(self):
        pass


class _SideAddon:
    def __init__(self, turn):
        self.turn = turn

    async def begin_turn(self, *args):
        return self.turn


@pytest.mark.asyncio
async def test_what_an_add_on_produces_beside_the_stream_reaches_it_and_the_run_still_finishes():
    chat = _FakeModel(
        messages=iter([AIMessage(content="Dr Smith is a cardiologist.")]),
        disable_streaming=True,
    )
    turn = _SideTurn()
    items = [
        item
        async for item in DeepAgent(addons=[_SideAddon(turn)]).run(
            _Model(chat), [], _Prompt(), _context()
        )
    ]
    *events, finished = items
    assert isinstance(finished, RunFinished)
    assert {"event_type": "adaptive_status", "text": "Looking things up"} in events
    assert (
        turn.attached[0] is not None and turn.attached[-1] is None
    )  # detached when the stream ended
    assert finished.messages[-1]["data"]["content"] == "Dr Smith is a cardiologist."
