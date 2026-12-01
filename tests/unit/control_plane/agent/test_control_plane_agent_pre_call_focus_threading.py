"""Copied from ``tests/unit/workflow/test_pre_call_focus_threading.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

"""
Gates for the chat-path ``pre_selected_context`` plumbing — the channel that
carries "the rep opened this from Dr X's flashcard" from the request to the prompt.

The hops, all locked below:

    POST /workflow/execute-streaming  (MessageRequest.pre_selected_context)
      -> WorkflowService.execute_streaming  (merged into options["metadata"])
      -> _session_metadata_from_options     (already existed, for device coords)
      -> AgentContext.session_metadata (the agent harness)
      -> provider.get_system_prompt(pre_selected_context=...)

Two deliberate design constraints are asserted here because both are easy to
"helpfully" break later:

  * **It rides in ``options["metadata"]``, alongside the device coords**, using the
    same immutable merge — so neither channel clobbers the other.
  * **``MessageRequest`` gains ONE named field, not a generic ``metadata`` dict.**
    The frontend already posts ``metadata: {latitude, longitude}`` in the chat body
    (chatService.ts), which pydantic silently drops today because no such field
    exists; chat location really arrives via ``X-Device-*`` headers. Adding a
    generic ``metadata`` field would suddenly start honouring those body coords and
    create a second, competing location source. Guarded by
    ``test_message_request_has_no_generic_metadata_field``.

Run with:
  src/.venv/bin/python -m pytest tests/unit/workflow/test_pre_call_focus_threading.py -v
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

src_path = Path(__file__).resolve().parents[3] / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

import control_plane.features.conversations.services.chat_turn as se  # noqa: E402
from control_plane.agent.context.builder import (  # noqa: E402
    pre_selected_context,
    prompt_cache_key,
)
from control_plane.agent.context.builder import (
    pre_selected_context_from_session_metadata as _pre_selected_context_from_session_metadata,  # noqa: E501
)
from control_plane.features.conversations.services.chat_turn import (  # noqa: E402
    _session_metadata_from_options,
)
from libs.data_models.workflow.workflow_models import MessageRequest  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.anyio]

_FOCUS = {
    "hcps": [{"hcp_name": "Aaron Turcotte Henderson", "provider_user_id": "7186107"}]
}


@pytest.fixture
def anyio_backend():
    """Pin async tests to the asyncio backend only (repo convention)."""
    return "asyncio"


def _fake_agent(session_metadata=None, **overrides):
    """A stand-in carrying just the attributes the methods under test read.

    The two functions here are plain readers of the turn's context, so a
    stand-in with just those attributes is both honest and hermetic.
    """
    attrs = {
        "tenant_id": "clienta",
        "source": "clienta",
        "provider_user_id": "rep@its.clienta.com",
        "session_metadata": session_metadata
        if isinstance(session_metadata, dict)
        else {},
        **overrides,
    }
    return SimpleNamespace(**attrs)


# ── 1. The request contract ─────────────────────────────────────────────────────


class TestMessageRequest:
    def test_accepts_pre_selected_context(self):
        req = MessageRequest(
            query="what should I know about this hcp", pre_selected_context=_FOCUS
        )
        assert req.pre_selected_context == _FOCUS

    def test_pre_selected_context_defaults_to_none(self):
        assert MessageRequest(query="hi").pre_selected_context is None

    def test_message_request_has_no_generic_metadata_field(self):
        """See module docstring — a generic ``metadata`` field would silently
        activate the device coords the FE already posts in the body, competing
        with the authoritative ``X-Device-*`` headers."""
        assert "metadata" not in MessageRequest.model_fields


# ── 2. Extraction out of session metadata ───────────────────────────────────────


class TestPreSelectedContextFromSessionMetadata:
    def test_extracts_the_payload(self):
        metadata = {"pre_selected_context": _FOCUS}
        assert _pre_selected_context_from_session_metadata(metadata) == _FOCUS

    @pytest.mark.parametrize(
        "metadata",
        [
            None,
            {},
            {"pre_selected_context": None},
            {"latitude": 1.0},
            "nope",
            42,
            ["x"],
        ],
    )
    def test_missing_or_malformed_metadata_returns_none(self, metadata):
        assert _pre_selected_context_from_session_metadata(metadata) is None

    @pytest.mark.parametrize("value", ["a string", ["a", "list"], 42])
    def test_non_dict_payload_returns_none(self, value):
        """A malformed payload must not reach the prompt builder as a non-dict."""
        metadata = {"pre_selected_context": value}
        assert _pre_selected_context_from_session_metadata(metadata) is None

    def test_coexists_with_device_coords(self):
        """Both channels share ``options['metadata']`` — neither may shadow the other."""
        metadata = {
            "latitude": 37.44,
            "longitude": -122.14,
            "pre_selected_context": _FOCUS,
        }
        assert _pre_selected_context_from_session_metadata(metadata) == _FOCUS
        assert (
            _session_metadata_from_options({"metadata": metadata})["latitude"] == 37.44
        )


# ── 3. The agent reads it, and keys its prompt cache on it ──────────────────────


class TestAgentReadsFocus:
    def test_focus_is_read_off_session_metadata(self):
        agent = _fake_agent({"pre_selected_context": _FOCUS})
        assert pre_selected_context(agent) == _FOCUS

    @pytest.mark.parametrize("metadata", [None, {}, {"latitude": 1.0}])
    def test_no_focus_is_none(self, metadata):
        assert pre_selected_context(_fake_agent(metadata)) is None

    def test_prompt_cache_key_separates_focused_from_unfocused(self):
        """The key is (tenant, source, rep). A focused turn carries an extra tail
        block, so it must not claim the unfocused turn's cache slot — that would
        report a hit against a prefix that no longer matches."""
        focused = prompt_cache_key(_fake_agent({"pre_selected_context": _FOCUS}))
        plain = prompt_cache_key(_fake_agent({}))
        assert focused != plain

    def test_prompt_cache_key_is_stable_across_a_reps_focused_turns(self):
        """Still per-rep, not per-HCP — keying by HCP would scatter routing and
        defeat the caching this key exists to enable."""
        other_hcp = {
            "hcps": [{"hcp_name": "Jane Meshad", "provider_user_id": "7186108"}]
        }
        a = prompt_cache_key(_fake_agent({"pre_selected_context": _FOCUS}))
        b = prompt_cache_key(_fake_agent({"pre_selected_context": other_hcp}))
        assert a == b

    def test_prompt_cache_key_still_separates_reps(self):
        a = prompt_cache_key(_fake_agent({}, provider_user_id="rep_a"))
        b = prompt_cache_key(_fake_agent({}, provider_user_id="rep_b"))
        assert a != b


# ── 4. The chat turn still forwards session metadata to the agent ─────────────


class TestTheTurnForwardsSessionMetadata:
    async def test_session_metadata_carries_the_focus_into_the_agent(self, monkeypatch):
        from unittest.mock import AsyncMock

        agent = SimpleNamespace(
            session_store=AsyncMock(), run=AsyncMock(return_value=[])
        )
        monkeypatch.setattr(se, "orchestration", lambda: agent)
        monkeypatch.setattr(se, "_get_session_messages", AsyncMock(return_value=[1, 2]))
        monkeypatch.setattr(se, "session_repo_get_async", AsyncMock(return_value={}))
        monkeypatch.setattr(se, "_update_run", AsyncMock())
        await se.run_streaming_execution_with_redis_bus(
            session_id="s",
            run_id="r",
            message="hi",
            user_id="u",
            user_email="e",
            tenant_id="clienta",
            provider_user_id="rep@its.clienta.com",
            options={
                "metadata": {"pre_selected_context": _FOCUS},
                "skip_generation_title": True,
            },
        )
        request = agent.run.await_args.args[0]
        assert request.session_metadata["pre_selected_context"] == _FOCUS
