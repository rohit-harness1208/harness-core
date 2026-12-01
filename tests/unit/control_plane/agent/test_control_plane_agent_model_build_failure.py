"""When the agent's model cannot be built, the stream gets what it got before.

Old: ``libs.workflow.agent.HarnessAgent`` built its model in ``__init__``; with no
OpenAI key and no Azure key that raised inside ``_create_agent``, so the run's
caller published only its ``WorkflowErrorEvent`` (and the "failed" status). New:
the model is built on the first model call; the failure must give the same
stream events, in the same order, and re-raise the same error type.

Both sides run ``run_streaming_execution_with_redis_bus`` (new: the chat turn,
which runs the agent harness) with a recording streaming bus and the same faked
session, runs, tools and prompt.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from control_plane.agent import orchestration as new_orchestration
from control_plane.agent.context import builder as new_builder
from control_plane.agent.runtime.langgraph_agent import LangGraphAgent
from control_plane.agent.tools import registry as new_registry
from control_plane.config import reset_settings
from control_plane.features.conversations.services import chat_turn as new
from control_plane.prompts.base import RenderedPrompt
from control_plane.tenancy.services.client_config import load_client_config
from libs.workflow import agent as old_agent
from libs.workflow import streaming_execution as old

VOLATILE = {"timestamp", "message_id"}


class RecordingBus:
    def __init__(self):
        self.calls = []

    async def start_execution(self, session_id):
        self.calls.append(("start_execution", session_id))

    async def complete_execution(self, session_id):
        self.calls.append(("complete_execution", session_id))

    async def handle_session_run_streaming_status(self, session_id, status, run_id):
        self.calls.append(("status", session_id, status, run_id))

    async def publish(self, session_id, event):
        event = {k: v for k, v in event.items() if k not in VOLATILE}
        self.calls.append(("publish", session_id, event))


def _tools_provider():
    provider = MagicMock()
    provider.get_workflow_tools_for_persona.return_value = []
    provider.tools_for_session.return_value = []
    provider.tools.return_value = []
    return provider


async def _run(module, monkeypatch, bus):
    monkeypatch.setattr(module, "session_repo_get_async", AsyncMock(return_value={}))
    monkeypatch.setattr(module, "run_repo_list_by_session_id", lambda sid: [])
    with pytest.raises(Exception) as raised:
        await module.run_streaming_execution_with_redis_bus(
            session_id="s1",
            run_id="r1",
            message="hello",
            user_id="u1",
            user_email="rep@example.test",
            tenant_id="clienta",
            provider_user_id="rep-1",
            options={"skip_generation_title": True},
        )
    return bus.calls, type(raised.value).__name__


@pytest.mark.asyncio
async def test_a_model_that_cannot_be_built_streams_like_before(monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_KEY_GPT", "OPENAI_ENDPOINT_GPT_5_2"):
        monkeypatch.delenv(name, raising=False)
    reset_settings()  # the gateway reads the process Settings

    # Old side: tools faked; the model build raises in __init__.
    monkeypatch.setattr(
        old_agent, "get_workflow_tools_provider", lambda tenant: _tools_provider()
    )
    old_bus = RecordingBus()
    monkeypatch.setattr(old, "streaming_bus", old_bus)
    old_calls, old_error = await _run(old, monkeypatch, old_bus)

    # New side: same tools and a prompt; the model build raises on first call.
    # The chat turn and the agent share the kernel's session store.
    new_bus = RecordingBus()
    kernel = SimpleNamespace(session_store=new_bus, runtime=LangGraphAgent())
    monkeypatch.setattr(new_orchestration, "current_kernel", lambda: kernel)
    monkeypatch.setattr(new_registry, "tool_provider", lambda t: _tools_provider())
    monkeypatch.setattr(
        new_orchestration,
        "get_tenant_context",
        lambda: SimpleNamespace(config=load_client_config("clienta")),
    )
    provider = MagicMock()
    provider.render.return_value = RenderedPrompt(text="SYSTEM", variant="v")
    registry = MagicMock()
    registry.get.return_value = provider
    with patch.object(new_builder, "get_extensions", return_value=registry):
        new_calls, new_error = await _run(new, monkeypatch, new_bus)

    reset_settings()
    assert new_error == old_error
    assert new_calls == old_calls
    published = [c for c in new_calls if c[0] == "publish"]
    # The run's start, then only its workflow error event (no agent-level error
    # event in between), as before.
    assert [c[2].get("event_type") or c[2].get("type") for c in published] == [
        "workflow_start",
        "error",
    ]
    assert new_error == "OpenAIError"
