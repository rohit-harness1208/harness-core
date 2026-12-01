"""Core's ``ask_agent``: a voice call delegates one question to the chat agent.

- the tool runs one turn through ``AgentOrchestration`` (a fake runtime and
  store) with the call's rep, account, persona and a session of its own, and
  speaks a trimmed, single-line, markdown-free reply;
- a turn that outlives the timeout answers with the timeout text;
- the voice tool path resolves it by its slug and fills its voice needs;
- a chat session never binds it.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from control_plane.agent import AgentOrchestration
from control_plane.agent.runtime.base import AgentRuntime, RunFinished
from control_plane.agent.tools import registry
from control_plane.agent.tools.builtin import ask_agent as module
from control_plane.agent.tools.builtin import builtin_tool_class, builtin_tool_spec
from control_plane.agent.tools.builtin.ask_agent import (
    MAX_VAPI_RESULT_CHARS,
    TIMEOUT_TEXT,
    AskAgent,
    spoken_answer,
)
from control_plane.agent.tools.voice import VoiceToolRunner

ORCH = "control_plane.agent.orchestration"


class _Runtime(AgentRuntime):
    name = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    async def run(self, model, tools, prompt, context):
        self.calls.append((tools, context))
        yield {"event_type": "content_delta"}
        yield RunFinished(
            [
                {"type": "human", "data": {"content": "q"}},
                {
                    "type": "ai",
                    "data": {"content": self.reply, "additional_kwargs": {}},
                },
            ]
        )


@pytest.fixture(autouse=True)
def _no_real_pieces(monkeypatch):
    monkeypatch.setattr(f"{ORCH}.session_tools", lambda *a: ["tool"])
    monkeypatch.setattr(f"{ORCH}.document_sources", lambda *a: frozenset())
    monkeypatch.setattr(f"{ORCH}.LlmGateway", MagicMock())
    monkeypatch.setattr(f"{ORCH}.get_tenant_context", MagicMock())
    monkeypatch.setattr(f"{ORCH}.build_structured_data", lambda *a: [])
    monkeypatch.setattr(
        "control_plane.agent.context.builder.resolve_selected_user_persona",
        lambda tenant, rep, persona: persona,
    )
    # the deployment's tenant (a voice call names none)
    monkeypatch.setattr(
        "control_plane.agent.context.builder.tenant_key", lambda: "acme"
    )


def _tool(reply):
    runtime = _Runtime(reply)
    kernel = SimpleNamespace(runtime=runtime, session_store=AsyncMock())
    return AskAgent(AgentOrchestration(kernel)), runtime


def test_it_is_a_voice_only_builtin():
    assert builtin_tool_class("ask_agent") is AskAgent
    spec = builtin_tool_spec("ask_agent")
    assert spec.chat_description is None
    assert spec.voice.endpoint_slug == "ask-agent"
    assert spec.voice_required == ("query",)
    assert AskAgent.on_chat is False


@pytest.mark.asyncio
async def test_it_runs_one_agent_turn_and_returns_a_trimmed_spoken_answer():
    long = "## Top\n**Answer** first.\n| a | b |\n|---|---|\n" + "x" * 6000
    tool, runtime = _tool(long)
    result = await tool.run(
        {
            "query": "who grew most?",
            "provider_user_id": "rep-1",
            "user_id": "acct-1",
            "persona": "kam",
            "session_id": "call-1",
        }
    )
    text = result["context"]
    assert text.startswith("Top Answer first.")
    assert "\n" not in text and "**" not in text and "|" not in text
    assert text.endswith("[Truncated for voice. Full results available in chat.]")
    assert len(text) <= MAX_VAPI_RESULT_CHARS + 60

    tools, context = runtime.calls[0]
    assert tools == ["tool"]
    assert context.provider_user_id == "rep-1"
    assert context.user_id == "acct-1"
    assert context.persona == "kam"
    assert context.session_type == "voice"
    # its own session: the call's session gets none of the turn's events
    assert context.session_id.startswith("call-1-ask-agent-")
    assert context.messages[-1].content.startswith("who grew most?\n\n[Answering")


@pytest.mark.asyncio
async def test_an_on_event_listener_sees_the_runs_events_and_cannot_fail_it():
    from control_plane.agent.tools.builtin.ask_agent import ask

    tool, _ = _tool("Done.")
    seen = []

    async def listener(item):
        seen.append(item.get("event_type"))
        raise RuntimeError("a listener must never fail the turn")

    answer = await ask(tool.orchestration, "q?", session_id="call-1", on_event=listener)
    assert answer == "Done."
    assert seen == ["content_delta"]


@pytest.mark.asyncio
async def test_content_blocks_are_joined():
    tool, _ = _tool([{"type": "text", "text": "Up 3%."}, "Steady."])
    assert (await tool.run({"query": "q"}))["context"] == "Up 3%. Steady."


@pytest.mark.asyncio
async def test_an_empty_question_runs_no_turn():
    tool, runtime = _tool("unused")
    assert (await tool.run({"query": "  "}))["context"] == "No question was given."
    assert runtime.calls == []


@pytest.mark.asyncio
async def test_a_turn_past_the_timeout_answers_with_the_timeout_text(monkeypatch):
    class Slow:
        async def answer(self, request):
            await asyncio.sleep(1)

    monkeypatch.setattr(module, "TIMEOUT_SECONDS", 0.01)
    result = await AskAgent(Slow()).run({"query": "q"})
    assert result["context"] == TIMEOUT_TEXT


def test_spoken_answer_of_nothing():
    assert spoken_answer(None) == "Execution Completed"


@pytest.mark.asyncio
async def test_the_voice_path_resolves_it_and_fills_its_needs(monkeypatch):
    tool = AskAgent()
    seen = {}

    async def fake_run(args, config=None):
        seen.update(args)
        return {"context": "Spoken.", "extra_kwargs": None}

    tool.run = fake_run
    monkeypatch.setattr(registry, "enabled_builtins", lambda: {"ask_agent": tool})
    monkeypatch.setattr(registry, "tool_provider", lambda tenant: MagicMock())
    monkeypatch.setattr(
        "control_plane.agent.tools.voice.apply_langfuse", lambda **kw: None
    )
    assert registry.route_tool_name("acme", "ask-agent") == "ask_agent"
    body = {
        "message": {
            "toolCallList": [{"id": "tc1", "function": {"arguments": {"query": "q?"}}}],
            "assistant": {
                "metadata": {
                    "tamUserId": "rep-1",
                    "userId": "acct-1",
                    "persona": "kam",
                    "sessionId": "call-1",
                }
            },
        }
    }
    response = await VoiceToolRunner().invoke("acme", "ask-agent", body)
    assert response == {"results": [{"toolCallId": "tc1", "result": "Spoken."}]}
    assert seen == {
        "query": "q?",
        "provider_user_id": "rep-1",
        "user_id": "acct-1",
        "persona": "kam",
        "session_id": "call-1",
    }


def test_a_chat_session_never_binds_it(monkeypatch):
    tool = AskAgent()
    monkeypatch.setattr(registry, "enabled_builtins", lambda: {"ask_agent": tool})
    provider = MagicMock()
    provider.tools.return_value = []
    provider.tools_for_session.return_value = []
    monkeypatch.setattr(registry, "tool_provider", lambda tenant: provider)
    assert registry.session_tools("acme", None, "rep", "text") == []
    assert registry.session_tools("acme", None, "rep", "voice") == []
