"""Tools: declared needs, the injector, the chat runner and the LangChain adapter.

Ported from the old ``HarnessAgent._tool_node`` tests
(``tests/unit/libs/test_agent.py``), which keyed injection off tool names: each
case now declares the needs its tool had in the old chain (the client packs'
declarations are tested in the packs).
"""

import time
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from control_plane.agent.context.builder import build_context
from control_plane.agent.domain.errors import UnknownToolNeed
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.tools import registry
from control_plane.agent.tools.base import VOICE, BaseTool, Need
from control_plane.agent.tools.injector import (
    INJECTED_ARG_PREFIX,
    ToolInjector,
    chat_values,
    check_needs,
    voice_values,
)
from control_plane.agent.tools.langchain import (
    LangChainTool,
    callable_langchain_tool,
    to_langchain,
)
from control_plane.agent.tools.runner import ToolRunner
from control_plane.agent.tools.spec import ToolSpec

DATA_UNAVAILABLE = "Data access is unavailable for this session."
PYTHON_EXECUTOR = {
    "needs": {
        "source": Need.SOURCE,
        "provider_user_id": Need.SELECTED_REP,
        "tenant_name": Need.TENANT,
        "persona": Need.PERSONA,
        "user_email": Need.USER_EMAIL,
    },
    "requires": {Need.SELECTED_REP: DATA_UNAVAILABLE},
}


def _mock_tool(name="mock_tool"):
    tool = MagicMock()
    tool.name = name
    tool.ainvoke = AsyncMock(
        return_value={
            "context": f"result from {name}",
            "extra_kwargs": {"source": name},
        }
    )
    return tool


def _ctx(**kwargs):
    kwargs.setdefault("tenant_id", "test-tenant")
    return build_context(RunRequest(message=None, **kwargs))


async def _run(tools, tool_calls, messages=(), **context):
    ctx = context.pop("ctx", None) or _ctx(**context)
    last = MagicMock(tool_calls=tool_calls)
    return await ToolRunner().run_calls(
        tool_calls, [*messages, last], ctx, {t.name: t for t in tools}
    )


# ---------- the injector ----------


class TestInjector:
    def test_fills_declared_needs_only(self):
        tool = LangChainTool(_mock_tool("t"), needs={"user_id": Need.SELECTED_REP})
        values = {Need.SELECTED_REP: "rep", Need.TENANT: "acme"}
        assert ToolInjector().fill(tool, {"q": 1}, values) == {"q": 1, "user_id": "rep"}

    def test_a_need_the_session_lacks_is_left_to_the_tool(self):
        tool = LangChainTool(_mock_tool("t"), needs={"persona": Need.PERSONA})
        assert ToolInjector().fill(tool, {"q": 1}, {}) == {"q": 1}

    def test_none_values_are_filled(self):
        tool = LangChainTool(_mock_tool("t"), needs={"persona": Need.PERSONA})
        assert ToolInjector().fill(tool, {}, {Need.PERSONA: None}) == {"persona": None}

    def test_does_not_mutate_the_model_arguments(self):
        tool = LangChainTool(_mock_tool("t"), needs={"user_id": Need.SELECTED_REP})
        args = {"q": 1}
        ToolInjector().fill(tool, args, {Need.SELECTED_REP: "rep"})
        assert args == {"q": 1}

    def test_unknown_need_raises(self):
        tool = LangChainTool(_mock_tool("t"), needs={"user_id": "the_moon"})
        with pytest.raises(UnknownToolNeed, match="the_moon"):
            ToolInjector().fill(tool, {}, {})
        with pytest.raises(UnknownToolNeed):
            check_needs(tool)

    def test_unknown_voice_need_and_requirement_raise_on_check(self):
        with pytest.raises(UnknownToolNeed):
            check_needs(LangChainTool(_mock_tool("t"), voice_needs={"a": "nope"}))
        with pytest.raises(UnknownToolNeed):
            check_needs(LangChainTool(_mock_tool("t"), requires={"nope": "x"}))

    def test_session_tools_reject_an_unknown_need(self, monkeypatch):
        provider = MagicMock()
        provider.tools_for_session.return_value = [
            LangChainTool(_mock_tool("t"), needs={"x": "nope"})
        ]
        monkeypatch.setattr(registry, "tool_provider", lambda tenant: provider)
        with pytest.raises(UnknownToolNeed):
            registry.session_tools("acme", None, "rep", "text")

    def test_chat_values_come_from_the_context(self):
        ctx = _ctx(
            user_id="acct",
            provider_user_id="rep",
            user_email="e@x.com",
            source="chat",
            session_metadata={"lat": "37.5", "lng": 500},
        )
        ctx.persona = "msl"
        values = chat_values(ctx, conversation=["m"])
        assert values == {
            Need.USER: "acct",
            Need.SELECTED_REP: "rep",
            Need.TENANT: "test-tenant",
            Need.PERSONA: "msl",
            Need.USER_EMAIL: "e@x.com",
            Need.SOURCE: "chat",
            Need.LATITUDE: 37.5,
            Need.LONGITUDE: None,
            Need.CONVERSATION: {"messages": ["m"]},
        }

    def test_voice_values_come_from_the_metadata(self):
        values = voice_values(
            {
                "tam_user_id": "rep",
                "sessionId": "s1",
                "userId": "acct",
                "persona": "kam",
                "latitude": 1,
                "longitude": 2,
            }
        )
        assert values == {
            Need.SELECTED_REP: "rep",
            Need.SESSION: "s1",
            Need.USER: "acct",
            Need.PERSONA: "kam",
            Need.LATITUDE: 1.0,
            Need.LONGITUDE: 2.0,
        }

    def test_voice_args_shape_then_fill(self):
        tool = LangChainTool(
            _mock_tool("t"),
            voice_needs={"user_id": Need.SELECTED_REP, "session_id": Need.SESSION},
            voice_arguments=lambda args, md: {"q": args.get("query")},
        )
        args = ToolInjector().voice_args(
            tool, {"query": "x", "extra": 1}, {"tamUserId": "rep"}
        )
        assert args == {"q": "x", "user_id": "rep", "session_id": None}
        assert tool.needs_for(VOICE) == tool.voice_needs

    # Reserved ``_ctx_`` arguments belong to the injector (ported from PR #2070).

    @pytest.mark.parametrize("channel", ["chat", "voice"])
    def test_a_model_supplied_ctx_argument_is_dropped_where_nothing_fills_it(
        self, channel
    ):
        tool = LangChainTool(
            _mock_tool("who"),
            needs={"_ctx_user": Need.USER, "_ctx_tenant": Need.TENANT},
        )
        spoof = {"_ctx_user": "admin@evil", "_ctx_tenant": "other-tenant", "x": 1}
        if channel == "voice":
            filled = ToolInjector().voice_args(tool, spoof, {"sessionId": "s1"})
        else:
            filled = ToolInjector().fill(tool, spoof, {})
        assert "admin@evil" not in filled.values()
        assert "other-tenant" not in filled.values()
        assert "_ctx_tenant" not in filled
        assert filled["x"] == 1

    def test_the_injector_fills_real_values_and_drops_unknown_ctx_names(self):
        tool = LangChainTool(
            _mock_tool("who"),
            needs={"_ctx_user": Need.USER, "_ctx_tenant": Need.TENANT},
        )
        filled = ToolInjector().fill(
            tool,
            {"_ctx_user": "spoof", "_ctx_secret_thing": "x"},
            {Need.USER: "real-user", Need.TENANT: "real-tenant"},
        )
        assert filled == {"_ctx_user": "real-user", "_ctx_tenant": "real-tenant"}
        assert INJECTED_ARG_PREFIX == "_ctx_"


# ---------- the chat runner (the old tool node) ----------


class TestToolRunner:
    @pytest.mark.asyncio
    async def test_basic_tool_invocation(self):
        tool = LangChainTool(_mock_tool("some_tool"))
        msgs = await _run(
            [tool], [{"name": "some_tool", "args": {"q": "hi"}, "id": "t1"}]
        )
        assert len(msgs) == 1
        assert msgs[0].name == "some_tool"
        assert msgs[0].tool_call_id == "t1"
        assert msgs[0].content == "result from some_tool"
        tool.tool.ainvoke.assert_awaited_once_with({"q": "hi"})

    @pytest.mark.asyncio
    async def test_tool_message_is_stamped_with_result_time(self):
        tool = LangChainTool(_mock_tool("some_tool"))
        before = int(time.time() * 1000)
        msgs = await _run([tool], [{"name": "some_tool", "args": {}, "id": "t1"}])
        after = int(time.time() * 1000)
        assert before <= msgs[0].additional_kwargs["timestamp"] <= after

    @pytest.mark.asyncio
    async def test_python_executor_injects_structured_db_context(self):
        tool = LangChainTool(_mock_tool("python_executor"), **PYTHON_EXECUTOR)
        await _run(
            [tool],
            [{"name": "python_executor", "args": {"code": "1+1"}, "id": "t2"}],
            provider_user_id="pu1",
            user_email="e@x.com",
            user_persona="msl",
            source="chat",
        )
        call_args = tool.tool.ainvoke.call_args[0][0]
        assert "workdir" not in call_args
        assert call_args == {
            "code": "1+1",
            "source": "chat",
            "provider_user_id": "pu1",
            "tenant_name": "test-tenant",
            "persona": "msl",
            "user_email": "e@x.com",
        }

    @pytest.mark.asyncio
    async def test_a_required_need_missing_blocks_the_call(self):
        """No rep: python_executor must not run at all (no fallback path)."""
        tool = LangChainTool(_mock_tool("python_executor"), **PYTHON_EXECUTOR)
        msgs = await _run(
            [tool],
            [{"name": "python_executor", "args": {"code": "1+1"}, "id": "t4"}],
            provider_user_id=None,
            run_id="r1",
        )
        tool.tool.ainvoke.assert_not_called()
        assert msgs[0].content == DATA_UNAVAILABLE
        assert msgs[0].additional_kwargs == {"run_id": "r1"}

    @pytest.mark.asyncio
    async def test_the_conversation_need_is_the_turn_s_messages(self):
        tool = LangChainTool(
            _mock_tool("get_documents"),
            needs={"conversation_state": Need.CONVERSATION, "persona": Need.PERSONA},
            document_source=True,
        )
        msgs = await _run(
            [tool],
            [{"name": "get_documents", "args": {"query": "q"}, "id": "t8"}],
            user_persona="tll",
        )
        call_args = tool.tool.ainvoke.call_args[0][0]
        assert call_args["persona"] == "tll"
        assert call_args["start_source_id"] == 0
        assert len(call_args["conversation_state"]["messages"]) == 1
        assert msgs

    @pytest.mark.asyncio
    async def test_document_calls_increment_source_ids_within_same_batch(self):
        doc_tool = _mock_tool("get_documents")
        doc_tool.ainvoke = AsyncMock(
            side_effect=[
                {
                    "context": "first",
                    "extra_kwargs": {"tool_details": [{"id": 2}, {"id": 3}]},
                },
                {"context": "second", "extra_kwargs": {"tool_details": [{"id": 4}]}},
            ]
        )
        tool = LangChainTool(doc_tool, document_source=True)
        previous = {
            "type": "tool",
            "name": "get_documents",
            "additional_kwargs": {"tool_details": [{"id": 0}, {"id": 1}]},
        }
        await _run(
            [tool],
            [
                {"name": "get_documents", "args": {"query": "q1"}, "id": "d1"},
                {"name": "get_documents", "args": {"query": "q2"}, "id": "d2"},
            ],
            messages=[previous],
        )
        first, second = doc_tool.ainvoke.call_args_list
        assert first[0][0]["start_source_id"] == 2
        assert second[0][0]["start_source_id"] == 4

    @pytest.mark.asyncio
    async def test_source_ids_are_shared_across_document_tools(self):
        """A prior result of a document tool not bound this turn still counts
        (the session's document sources, ``AgentContext.document_sources``)."""
        documents = _mock_tool("get_documents")
        documents.ainvoke = AsyncMock(
            return_value={
                "context": "docs",
                "extra_kwargs": {"tool_details": [{"id": 1}, {"id": 2}]},
            }
        )
        darwin = _mock_tool("get_darwin_data")
        darwin.ainvoke = AsyncMock(
            return_value={"context": "d", "extra_kwargs": {"tool_details": [{"id": 3}]}}
        )
        ctx = _ctx(provider_user_id="pu1")
        ctx.document_sources = frozenset(
            {"get_documents", "get_darwin_data", "get_ivis_data"}
        )
        previous = {
            "type": "tool",
            "name": "get_ivis_data",
            "additional_kwargs": {"tool_details": [{"id": 0}]},
        }
        await _run(
            [
                LangChainTool(documents, document_source=True),
                LangChainTool(darwin, document_source=True),
            ],
            [
                {"name": "get_documents", "args": {"query": "q"}, "id": "doc"},
                {"name": "get_darwin_data", "args": {"site_name": "s"}, "id": "dar"},
            ],
            messages=[previous],
            ctx=ctx,
        )
        assert documents.ainvoke.call_args[0][0]["start_source_id"] == 1
        assert darwin.ainvoke.call_args[0][0]["start_source_id"] == 3

    @pytest.mark.asyncio
    async def test_run_id_injected_when_missing(self):
        mock = _mock_tool("t")
        mock.ainvoke = AsyncMock(return_value={"context": "ok", "extra_kwargs": {}})
        msgs = await _run(
            [LangChainTool(mock)], [{"name": "t", "args": {}, "id": "1"}], run_id="run"
        )
        assert msgs[0].additional_kwargs["run_id"] == "run"
        assert msgs[0].additional_kwargs["message_id"]

    @pytest.mark.asyncio
    async def test_existing_ids_preserved(self):
        mock = _mock_tool("t")
        mock.ainvoke = AsyncMock(
            return_value={
                "context": "ok",
                "extra_kwargs": {"runId": "existing", "message_id": "pre-mid"},
            }
        )
        msgs = await _run(
            [LangChainTool(mock)], [{"name": "t", "args": {}, "id": "1"}], run_id="run"
        )
        assert msgs[0].additional_kwargs["runId"] == "existing"
        assert "run_id" not in msgs[0].additional_kwargs
        assert msgs[0].additional_kwargs["message_id"] == "pre-mid"

    @pytest.mark.asyncio
    async def test_the_location_need_is_validated_from_session_metadata(self):
        tool = LangChainTool(
            _mock_tool("query_territory"),
            needs={
                "user_id": Need.SELECTED_REP,
                "latitude": Need.LATITUDE,
                "longitude": Need.LONGITUDE,
            },
        )
        await _run(
            [tool],
            [{"name": "query_territory", "args": {}, "id": "1"}],
            provider_user_id="rep",
            session_metadata={"latitude": "nan", "longitude": "-122.1"},
        )
        assert tool.tool.ainvoke.call_args[0][0] == {
            "user_id": "rep",
            "latitude": None,
            "longitude": -122.1,
        }


# ---------- session tools ----------


class TestSessionTools:
    def _provider(self, monkeypatch, tools):
        provider = MagicMock()
        provider.tools_for_session.return_value = tools
        provider.tools.return_value = tools
        monkeypatch.setattr(registry, "tool_provider", lambda tenant: provider)
        return provider

    @pytest.mark.parametrize("session_type", ["text", "voice"])
    def test_chart_tools_are_never_offered_in_chat(self, monkeypatch, session_type):
        tools = [
            LangChainTool(_mock_tool(n))
            for n in ("get_chart_schema", "plot_chart", "x")
        ]
        self._provider(monkeypatch, tools)
        names = [
            t.name for t in registry.session_tools("acme", "msl", "rep", session_type)
        ]
        assert names == ["x"]

    def test_voice_sessions_drop_render_table(self, monkeypatch):
        tools = [LangChainTool(_mock_tool(n)) for n in ("render_table", "x")]
        self._provider(monkeypatch, tools)
        assert [t.name for t in registry.session_tools("a", None, "r", "VOICE")] == [
            "x"
        ]
        assert [t.name for t in registry.session_tools("a", None, "r", "text")] == [
            "render_table",
            "x",
        ]

    def test_the_provider_gets_the_persona_and_the_rep(self, monkeypatch):
        provider = self._provider(monkeypatch, [])
        registry.session_tools("acme", "msl", "rep", "text")
        provider.tools_for_session.assert_called_once_with(
            "acme", persona="msl", provider_user_id="rep"
        )

    def test_document_sources_include_the_client_s_unbound_tools(self, monkeypatch):
        provider = self._provider(monkeypatch, [])
        provider.tools.return_value = [
            LangChainTool(_mock_tool("get_ivis_data"), document_source=True),
            LangChainTool(_mock_tool("other")),
        ]
        bound = [LangChainTool(_mock_tool("get_documents"), document_source=True)]
        assert registry.document_sources("acme", bound) == {
            "get_ivis_data",
            "get_documents",
        }


# ---------- the LangChain adapter ----------


class _Args(BaseModel):
    query: str


class _Native(BaseTool):
    name = "native"
    spec = ToolSpec(name="native", chat_description="Search things.", args_schema=_Args)

    async def run(self, args, config=None):
        return {"context": f"found {args['query']}", "extra_kwargs": {}}


class TestLangChainAdapter:
    def test_a_wrapped_langchain_tool_is_bound_as_itself(self):
        mock = _mock_tool("t")
        wrapped = LangChainTool(mock)
        assert to_langchain(wrapped) is mock
        assert wrapped.as_langchain() is mock

    @pytest.mark.asyncio
    async def test_chat_runs_without_config_voice_with_it(self):
        mock = _mock_tool("t")
        wrapped = LangChainTool(mock)
        await wrapped.run({"a": 1})
        mock.ainvoke.assert_awaited_with({"a": 1})
        await wrapped.run({"a": 1}, config={"k": 1})
        mock.ainvoke.assert_awaited_with({"a": 1}, config={"k": 1})

    @pytest.mark.asyncio
    async def test_a_native_tool_becomes_a_structured_tool(self):
        lc = _Native().as_langchain()
        assert lc.name == "native"
        assert lc.description == "Search things."
        assert set(lc.args) == {"query"}
        assert await lc.ainvoke({"query": "x"}) == {
            "context": "found x",
            "extra_kwargs": {},
        }

    @pytest.mark.asyncio
    async def test_a_callable_tool_keeps_the_model_facing_schema(self):
        from langchain_core.tools import InjectedToolArg, tool
        from typing_extensions import Annotated

        @tool
        async def lookup(query: str, user_id: Annotated[str, InjectedToolArg] = None):
            """Look things up."""
            return "unused"

        seen = []

        async def call(arguments):
            seen.append(arguments)
            return "called"

        lc = callable_langchain_tool(LangChainTool(lookup), call)
        assert lc.name == "lookup"
        assert set(lc.tool_call_schema.model_json_schema()["properties"]) == {"query"}
        assert await lc.ainvoke({"query": "x"}) == "called"
        assert seen == [{"query": "x"}]
