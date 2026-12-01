"""``AgentOrchestration.run``: one turn with the kernel's plugins.

Ported from the old ``HarnessAgent.run_with_streaming`` tests
(``tests/unit/libs/test_agent.py``): the message's ids, the events published
in order, the data-freshness rows on the last AI message, the error reporting
(a ``failed`` status and an error event, then re-raise) and the model that
cannot be built (its own error, no event). The runtime is a fake plugin.
"""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import HumanMessage

from control_plane.agent import AgentOrchestration, RunRequest
from control_plane.agent.domain.errors import ModelBuildFailed
from control_plane.agent.runtime.base import AgentRuntime, RunFinished, TurnTimer

MODULE = "control_plane.agent.orchestration"
TIMING = "control_plane.agent.runtime.base._turn_timing_enabled"


class _Runtime(AgentRuntime):
    name = "fake"

    def __init__(self, items=(), error=None):
        self.items = list(items)
        self.error = error
        self.calls = []

    async def run(self, model, tools, prompt, context):
        self.calls.append((model, tools, prompt, context))
        for item in self.items:
            yield item
        if self.error is not None:
            raise self.error


def _orchestration(runtime, refresh_logs=None):
    store = AsyncMock()
    kernel = SimpleNamespace(runtime=runtime, session_store=store)
    return AgentOrchestration(kernel, refresh_logs=refresh_logs), store


@pytest.fixture(autouse=True)
def _no_real_pieces(monkeypatch):
    monkeypatch.setattr(f"{MODULE}.session_tools", lambda *a: ["tool"])
    monkeypatch.setattr(f"{MODULE}.document_sources", lambda *a: frozenset({"d"}))
    monkeypatch.setattr(f"{MODULE}.LlmGateway", MagicMock())
    monkeypatch.setattr(f"{MODULE}.get_tenant_context", MagicMock())
    gateway = __import__(MODULE, fromlist=["LlmGateway"]).LlmGateway
    gateway.for_client.return_value.route.return_value = SimpleNamespace(
        connector=SimpleNamespace(name="openai")
    )


def _request(message=None, **kwargs):
    kwargs.setdefault("tenant_id", "acme")
    kwargs.setdefault("session_id", "s1")
    kwargs.setdefault("run_id", "r1")
    return RunRequest(message=message or HumanMessage("hi", id="hmsg-1"), **kwargs)


def _published(store):
    return [c.args[1] for c in store.publish.await_args_list]


class TestRun:
    @pytest.mark.asyncio
    async def test_happy_path(self):
        event = {"event_type": "content_delta"}
        runtime = _Runtime([event, RunFinished([])])
        orchestration, store = _orchestration(runtime)
        message = HumanMessage("hi", id="hmsg-1")

        result = await orchestration.run(_request(message, provider_user_id=None))

        assert result == []
        assert message.additional_kwargs["run_id"] == "r1"
        assert message.additional_kwargs["message_id"] == "hmsg-1"
        assert _published(store) == [event]
        store.publish.assert_awaited_once_with("s1", event)
        model, tools, prompt, context = runtime.calls[0]
        assert tools == ["tool"]
        assert context.messages == [message]
        assert context.document_sources == {"d"}
        assert prompt.context is context
        assert isinstance(context.timer, TurnTimer)

    @pytest.mark.asyncio
    async def test_history_comes_before_the_new_message(self):
        runtime = _Runtime([RunFinished([])])
        orchestration, _ = _orchestration(runtime)
        history = [{"type": "human", "data": {"content": "before"}}]
        await orchestration.run(_request(existing_messages=history))
        context = runtime.calls[0][3]
        assert [m.content for m in context.messages] == ["before", "hi"]

    @pytest.mark.asyncio
    async def test_preserves_existing_ids_on_message(self):
        orchestration, _ = _orchestration(_Runtime([RunFinished([])]))
        message = HumanMessage(
            "hi", id="x", additional_kwargs={"runId": "original", "message_id": "pre"}
        )
        await orchestration.run(_request(message))
        assert "run_id" not in message.additional_kwargs
        assert message.additional_kwargs["message_id"] == "pre"

    @pytest.mark.asyncio
    async def test_publishes_structured_data_when_available(self):
        final = [{"type": "ai", "data": {"additional_kwargs": {}, "content": "hi"}}]
        structured = [{"doc_id": "x", "display_name": "X"}]
        lookup = MagicMock()
        orchestration, store = _orchestration(
            _Runtime([RunFinished(final)]), refresh_logs=lookup
        )
        with patch(f"{MODULE}.build_structured_data", return_value=structured) as build:
            result = await orchestration.run(_request(provider_user_id="pu1"))

        context = build.call_args[0][0]
        build.assert_called_once_with(context, "pu1", lookup)
        (event,) = _published(store)
        assert event["event_type"] == "post_run_info"
        assert event["thread_id"] == "r1"
        assert event["message"] == {"type": "StructuredDataLogs", "data": structured}
        assert result[0]["data"]["additional_kwargs"]["structured_data"] == structured

    @pytest.mark.asyncio
    async def test_empty_structured_data_is_not_published(self):
        final = [{"type": "ai", "data": {"additional_kwargs": {}}}]
        orchestration, store = _orchestration(_Runtime([RunFinished(final)]))
        with patch(f"{MODULE}.build_structured_data", return_value=[]):
            await orchestration.run(_request(provider_user_id="pu1"))
        store.publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_provider_user_id_skips_structured_data(self):
        final = [{"type": "ai", "data": {"additional_kwargs": {}}}]
        orchestration, store = _orchestration(_Runtime([RunFinished(final)]))
        with patch(f"{MODULE}.build_structured_data") as build:
            await orchestration.run(_request(provider_user_id=None))
        build.assert_not_called()
        store.publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cards_come_from_this_run_s_tool_messages_only(self):
        def tool(**kwargs):
            return {"type": "tool", "data": {"additional_kwargs": kwargs}}

        prior = tool(chart_data={"old": 1})
        final = [
            prior,
            {"type": "human", "data": {"additional_kwargs": {}}},
            tool(chart_data={"c": 1}, map_card={"m": 1}),
            tool(table_data={"t": 1}),
        ]
        orchestration, store = _orchestration(_Runtime([RunFinished(final)]))
        history = [{"type": "human", "data": {"content": "before"}}]
        await orchestration.run(_request(existing_messages=history))
        assert [e["event_type"] for e in _published(store)] == [
            "chart_data",
            "map_card",
            "table_data",
        ]
        assert _published(store)[0]["chart_data"] == {"c": 1}

    @pytest.mark.asyncio
    async def test_exception_streams_error_and_reraises(self):
        orchestration, store = _orchestration(_Runtime(error=ValueError("broke")))
        message = HumanMessage("hi", id="m", additional_kwargs={"run_id": "r-msg"})
        with pytest.raises(ValueError, match="broke"):
            await orchestration.run(_request(message))
        store.handle_session_run_streaming_status.assert_awaited_once_with(
            "s1", "failed", "r-msg"
        )
        store.publish.assert_awaited_once()
        assert store.publish.await_args.args[0] == "s1"

    @pytest.mark.asyncio
    async def test_a_model_that_cannot_be_built_raises_its_own_error_silently(self):
        original = RuntimeError("no key")
        orchestration, store = _orchestration(
            _Runtime(error=ModelBuildFailed(original))
        )
        with pytest.raises(RuntimeError) as raised:
            await orchestration.run(_request())
        assert raised.value is original
        store.publish.assert_not_awaited()
        store.handle_session_run_streaming_status.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_marks_first_tokens_from_the_events(self):
        events = [
            {"event_type": "reasoning_start"},
            {"event_type": "reasoning_delta"},
            {"event_type": "content_delta"},
            {"event_type": "tool_call"},
        ]
        runtime = _Runtime([*events, RunFinished([])])
        orchestration, _ = _orchestration(runtime)
        with patch(TIMING, return_value=True):
            await orchestration.run(_request())
        marks = runtime.calls[0][3].timer.marks
        assert set(marks) == {
            "first_reasoning",
            "first_token",
            "first_content",
            "first_tool_call",
            "total",
        }
        assert (
            marks["first_reasoning"] <= marks["first_token"] <= marks["first_content"]
        )

    def test_the_session_store_is_the_kernel_s(self):
        orchestration, store = _orchestration(_Runtime())
        assert orchestration.session_store is store


class TestTurnTimer:
    def _timer(self):
        context = SimpleNamespace(
            tenant_id="t",
            source="chat",
            session_type="text",
            run_id="r1",
            user_id="u",
            provider_user_id="p",
            persona="msl",
        )
        return TurnTimer(context)

    def test_mark_is_first_write_wins(self):
        timer = self._timer()
        timer.start()
        with patch(TIMING, return_value=True):
            timer.mark("first_openai_call")
            first = timer.marks["first_openai_call"]
            time.sleep(0.005)
            timer.mark("first_openai_call")
        assert timer.marks["first_openai_call"] == first

    def test_mark_is_a_noop_without_turn_start(self):
        timer = self._timer()
        with patch(TIMING, return_value=True):
            timer.mark("first_openai_call")
        assert timer.marks is None

    def test_disabled_flag_suppresses_marks_and_log(self):
        timer = self._timer()
        timer.start()
        with (
            patch(TIMING, return_value=False),
            patch("control_plane.agent.runtime.base.logger") as logger,
        ):
            timer.mark("first_openai_call")
            timer.log_turn()
        assert timer.marks == {}
        logger.info.assert_not_called()

    def test_log_renders_absent_marks_as_na(self):
        timer = self._timer()
        timer.start()
        timer.marks.update(first_openai_call=0.5, first_content=1.2)
        with (
            patch(TIMING, return_value=True),
            patch("control_plane.agent.runtime.base.logger") as logger,
        ):
            timer.log_turn()
        fmt, *args = logger.info.call_args[0]
        rendered = fmt % tuple(args)
        assert "[turn_timing]" in rendered
        assert "first_openai_call=0.500s" in rendered
        assert "first_content=1.200s" in rendered
        assert "first_reasoning=na" in rendered
        assert "total=" in rendered

    def test_log_is_a_noop_without_marks(self):
        timer = self._timer()
        with (
            patch(TIMING, return_value=True),
            patch("control_plane.agent.runtime.base.logger") as logger,
        ):
            timer.log_turn()
        logger.info.assert_not_called()

    @pytest.mark.parametrize(
        ("value", "enabled"),
        [("1", True), ("TRUE", True), ("yes", True), ("false", False), ("", False)],
    )
    def test_the_setting(self, monkeypatch, value, enabled):
        from control_plane.agent.runtime import base

        monkeypatch.setenv("HARNESS_TURN_TIMING_ENABLED", value)
        assert base._turn_timing_enabled() is enabled


class TestARealTurn:
    """The default runtime end to end: a fake model asks for a tool, the tool
    runs with its needs injected, the answer streams, the cards follow."""

    @pytest.mark.asyncio
    async def test_langgraph_turn_with_a_tool_call(self, monkeypatch):
        from langchain_core.language_models.fake_chat_models import (
            GenericFakeChatModel,
        )
        from langchain_core.messages import AIMessage

        from control_plane.agent.runtime.langgraph_agent import LangGraphAgent
        from control_plane.agent.tools.base import Need
        from control_plane.agent.tools.langchain import LangChainTool

        class Fake(GenericFakeChatModel):
            def bind_tools(self, tools, **kwargs):
                return self

        fake = Fake(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "t", "args": {"q": "x"}, "id": "c1"}],
                    ),
                    AIMessage(content="done"),
                ]
            ),
            disable_streaming=True,
        )
        model = SimpleNamespace(
            build=lambda prompt, tools: fake,
            request_kwargs=lambda key: {},
            history=lambda messages: messages,
        )
        lc_tool = MagicMock()
        lc_tool.name = "t"
        lc_tool.ainvoke = AsyncMock(
            return_value={"context": "ok", "extra_kwargs": {"map_card": {"m": 1}}}
        )
        tool = LangChainTool(lc_tool, needs={"user_id": Need.SELECTED_REP})
        monkeypatch.setattr(f"{MODULE}.session_tools", lambda *a: [tool])
        store = AsyncMock()
        kernel = SimpleNamespace(runtime=LangGraphAgent(), session_store=store)
        orchestration = AgentOrchestration(kernel)
        monkeypatch.setattr(orchestration, "model_for", lambda context: model)

        result = await orchestration.run(
            _request(provider_user_id="rep", client_system_prompt="SYSTEM")
        )

        lc_tool.ainvoke.assert_awaited_once_with({"q": "x", "user_id": "rep"})
        assert [m["type"] for m in result] == ["human", "ai", "tool", "ai"]
        assert result[-1]["data"]["content"] == "done"
        types = [e["event_type"] for e in _published(store)]
        assert "tool_result" in types
        assert types[-1] == "map_card"
