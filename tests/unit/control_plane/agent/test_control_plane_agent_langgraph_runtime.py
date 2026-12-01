"""The ``langgraph_agent`` runtime: the old agent's graph nodes and loop.

Ported from the old ``HarnessAgent`` tests (``tests/unit/libs/test_agent.py``):
``_should_continue``, ``_call_model`` (ids, timestamps, the prompt-cache key,
the Azure switches, the model built once) and ``_tool_node``, now on one
``LangGraphRun`` per turn; plus the turn's stream and ``RunFinished``.
"""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from control_plane.agent.context.builder import build_context
from control_plane.agent.domain.errors import ModelBuildFailed
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.runtime.base import RunFinished, TurnTimer
from control_plane.agent.runtime.langgraph_agent import LangGraphAgent, LangGraphRun
from control_plane.agent.tools.langchain import LangChainTool
from control_plane.connectors.llm import AgentModel
from control_plane.prompts.base import RenderedPrompt

TIMING = "control_plane.agent.runtime.base._turn_timing_enabled"


class _Prompt:
    def __init__(self, text="prompt"):
        self.text = text
        self.renders = 0

    def message(self):
        self.renders += 1
        return SystemMessage(self.text)

    def for_model(self):
        return RenderedPrompt(text=self.text, variant="test")


def _model(response=None, *, connector="openai", side_effect=None):
    """A real ``AgentModel`` over a mocked gateway; ``.bound`` is the model."""
    gateway = MagicMock()
    gateway.route.return_value = SimpleNamespace(
        connector=SimpleNamespace(name=connector)
    )
    bound = MagicMock()
    bound.ainvoke = AsyncMock(return_value=response, side_effect=side_effect)
    gateway.agent_model.return_value.model.bind_tools.return_value = bound
    model = AgentModel(gateway, reasoning={"effort": "low"})
    model.bound = bound
    model.gateway_mock = gateway
    return model


def _response(msg_id="msg-1", **kwargs):
    response = MagicMock()
    response.additional_kwargs = dict(kwargs)
    response.response_metadata = {}
    response.id = msg_id
    return response


def _mock_tool(name="mock_tool", result=None):
    tool = MagicMock()
    tool.name = name
    tool.ainvoke = AsyncMock(
        return_value=result
        or {"context": f"result from {name}", "extra_kwargs": {"source": name}}
    )
    return tool


def _run(tools=(), model=None, prompt=None, **context):
    context.setdefault("tenant_id", "test-tenant")
    ctx = build_context(RunRequest(message=None, **context))
    return LangGraphRun(
        model or _model(_response()), list(tools), prompt or _Prompt(), ctx
    )


# ---------- _should_continue ----------


class TestShouldContinue:
    @pytest.mark.asyncio
    async def test_returns_end_when_no_tool_calls(self):
        msg = MagicMock(tool_calls=[])
        assert await _run()._should_continue({"messages": [msg]}) == "end"

    @pytest.mark.asyncio
    async def test_returns_continue_when_tool_calls(self):
        msg = MagicMock(tool_calls=[{"name": "foo", "args": {}, "id": "1"}])
        assert await _run()._should_continue({"messages": [msg]}) == "continue"

    def test_graph_is_compiled(self):
        assert _run().graph is not None


# ---------- _call_model ----------


class TestCallModel:
    @pytest.mark.asyncio
    async def test_invokes_model_with_system_prompt(self):
        response = _response("msg-1")
        run = _run(model=_model(response), run_id="r1", provider_user_id="p1")
        result = await run._call_model({"messages": [MagicMock()]}, MagicMock())

        assert result == {"messages": [response]}
        assert response.additional_kwargs["run_id"] == "r1"
        assert response.additional_kwargs["message_id"] == "msg-1"
        sent = run.model.bound.ainvoke.call_args[0][0]
        assert sent[0].content == "prompt"

    @pytest.mark.asyncio
    async def test_the_model_is_built_once_with_the_tools(self):
        tool = LangChainTool(_mock_tool("alpha"))
        model = _model(_response())
        run = _run(tools=[tool], model=model)
        await run._call_model({"messages": []}, MagicMock())
        await run._call_model({"messages": []}, MagicMock())
        model.gateway_mock.agent_model.assert_called_once_with(
            "pre_call_agent",
            RenderedPrompt(text="prompt", variant="test"),
            reasoning={"effort": "low"},
            output_version="responses/v1",
            max_retries=3,
        )
        bind = model.gateway_mock.agent_model.return_value.model.bind_tools
        bind.assert_called_once_with([tool.tool])

    @pytest.mark.asyncio
    async def test_a_model_that_cannot_be_built_is_reported_as_such(self):
        model = _model(_response())
        model.gateway_mock.agent_model.side_effect = RuntimeError("no key")
        with pytest.raises(ModelBuildFailed) as failed:
            await _run(model=model)._call_model({"messages": []}, MagicMock())
        assert str(failed.value.original) == "no key"

    @pytest.mark.asyncio
    async def test_stamps_response_with_creation_time(self):
        response = _response("msg-3")
        before = int(time.time() * 1000)
        await _run(model=_model(response), run_id="r1")._call_model(
            {"messages": []}, MagicMock()
        )
        after = int(time.time() * 1000)
        assert before <= response.additional_kwargs["timestamp"] <= after

    @pytest.mark.asyncio
    async def test_keeps_existing_response_timestamp(self):
        response = _response("msg-4", timestamp=123)
        await _run(model=_model(response), run_id="r1")._call_model(
            {"messages": []}, MagicMock()
        )
        assert response.additional_kwargs["timestamp"] == 123

    @pytest.mark.asyncio
    async def test_preserves_existing_run_id(self):
        response = _response("msg-2", runId="existing-run")
        await _run(model=_model(response), run_id="r1")._call_model(
            {"messages": []}, MagicMock()
        )
        assert "run_id" not in response.additional_kwargs
        assert response.additional_kwargs["runId"] == "existing-run"

    @pytest.mark.asyncio
    async def test_no_run_id(self):
        response = _response("msg-10")
        await _run(model=_model(response), run_id=None)._call_model(
            {"messages": []}, MagicMock()
        )
        assert "run_id" not in response.additional_kwargs
        assert response.additional_kwargs["message_id"] == "msg-10"

    @pytest.mark.asyncio
    async def test_message_id_already_present(self):
        response = _response("msg-11", message_id="existing-mid")
        await _run(model=_model(response), run_id="r1")._call_model(
            {"messages": []}, MagicMock()
        )
        assert response.additional_kwargs["message_id"] == "existing-mid"

    @pytest.mark.asyncio
    async def test_passes_stable_prompt_cache_key(self):
        run = _run(run_id="r1", provider_user_id="rweis1@its.clienta.com", tenant_id="clienta")
        await run._call_model({"messages": []}, MagicMock())
        kwargs = run.model.bound.ainvoke.call_args.kwargs
        assert kwargs["prompt_cache_key"] == "clienta:chat:rweis1@its.clienta.com:nofocus"

    @pytest.mark.asyncio
    async def test_azure_model_omits_prompt_cache_key(self):
        """Azure OpenAI rejects prompt_cache_key ('Unrecognized request argument')."""
        run = _run(
            model=_model(_response(), connector="azure_openai"),
            provider_user_id="rweis1@its.clienta.com",
            tenant_id="clienta",
        )
        await run._call_model({"messages": []}, MagicMock())
        assert "prompt_cache_key" not in run.model.bound.ainvoke.call_args.kwargs

    @pytest.mark.asyncio
    async def test_azure_history_is_stripped_of_resource_bound_ids(self):
        history = [
            HumanMessage("hi"),
            AIMessage(content=[{"type": "reasoning", "id": "rs_1", "summary": []}]),
        ]
        run = _run(model=_model(_response(), connector="azure_openai"))
        await run._call_model({"messages": history}, MagicMock())
        sent = run.model.bound.ainvoke.call_args[0][0]
        assert len(sent) == 2  # the reasoning-only turn is dropped

    @pytest.mark.asyncio
    async def test_the_prompt_is_rendered_on_every_round_trip_from_its_cache(self):
        prompt = _Prompt("Be helpful.")
        run = _run(prompt=prompt)
        for _ in range(3):
            await run._call_model({"messages": []}, MagicMock())
        assert prompt.renders == 3
        for call in run.model.bound.ainvoke.call_args_list:
            assert call[0][0][0].content == "Be helpful."

    @pytest.mark.asyncio
    async def test_marks_first_openai_call(self):
        run = _run(provider_user_id="p1")
        run.timer.start()
        with patch(TIMING, return_value=True):
            await run._call_model({"messages": []}, MagicMock())
            first = run.timer.marks["first_openai_call"]
            await run._call_model({"messages": []}, MagicMock())
        assert run.timer.marks["first_openai_call"] == first


# ---------- _tool_node ----------


class TestToolNode:
    @pytest.mark.asyncio
    async def test_runs_each_call_through_the_runner(self):
        tool_a = LangChainTool(_mock_tool("tool_a"))
        tool_b = LangChainTool(_mock_tool("tool_b"))
        run = _run(tools=[tool_a, tool_b], run_id="r1")
        last = MagicMock()
        last.tool_calls = [
            {"name": "tool_a", "args": {"x": 1}, "id": "tc-a"},
            {"name": "tool_b", "args": {"y": 2}, "id": "tc-b"},
        ]
        result = await run._tool_node({"messages": [last]})
        assert [m.name for m in result["messages"]] == ["tool_a", "tool_b"]
        assert [m.tool_call_id for m in result["messages"]] == ["tc-a", "tc-b"]
        tool_a.tool.ainvoke.assert_awaited_once_with({"x": 1})

    @pytest.mark.asyncio
    async def test_injects_declared_needs(self):
        tool = LangChainTool(
            _mock_tool("get_site_info"),
            needs={"user_id": "selected_rep", "persona": "persona"},
        )
        run = _run(tools=[tool], provider_user_id="pu1", user_persona="tam")
        last = MagicMock(tool_calls=[{"name": "get_site_info", "args": {}, "id": "t"}])
        await run._tool_node({"messages": [last]})
        assert tool.tool.ainvoke.call_args[0][0] == {"user_id": "pu1", "persona": "tam"}


# ---------- the stream ----------


class TestStream:
    @pytest.mark.asyncio
    async def test_events_then_run_finished(self):
        run = _run(run_id="r1")
        chunk = HumanMessage("hi")

        async def astream(*args, **kwargs):
            yield (chunk, {})

        run.graph = MagicMock()
        run.graph.astream = astream
        run.graph.get_state.return_value = SimpleNamespace(
            values={"messages": [HumanMessage("hi")]}
        )
        items = [item async for item in run.stream()]
        assert items[0]["event_type"] == "human_message"
        assert items[0]["run_id"] == "r1"
        assert isinstance(items[-1], RunFinished)
        assert items[-1].messages[0]["type"] == "human"
        run.graph.get_state.assert_called_once_with(run.config)

    @pytest.mark.asyncio
    async def test_skipped_chunks_are_not_emitted(self):
        run = _run()
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = [{"type": "function_call", "name": None, "arguments": None}]
        chunk.tool_calls = []

        async def astream(*args, **kwargs):
            yield (chunk, {})

        run.graph = MagicMock()
        run.graph.astream = astream
        run.graph.get_state.return_value = SimpleNamespace(values={"messages": []})
        items = [item async for item in run.stream()]
        assert items == [RunFinished([])]


def test_the_runtime_builds_one_run_per_turn_with_its_checkpointer():
    saver = MagicMock()
    runtime = LangGraphAgent(checkpointer=lambda: saver)
    ctx = build_context(RunRequest(message=None, tenant_id="t"))
    ctx.timer = TurnTimer(ctx)
    with patch("control_plane.agent.runtime.langgraph_agent.StateGraph") as state_graph:
        run = runtime.start(_model(_response()), [], _Prompt(), ctx)
    state_graph.return_value.compile.assert_called_once_with(checkpointer=saver)
    assert run.timer is ctx.timer
