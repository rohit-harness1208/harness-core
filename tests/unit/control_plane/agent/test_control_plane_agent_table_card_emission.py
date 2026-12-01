"""Copied from ``tests/unit/workflow/test_table_card_emission.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

"""``table_data`` SSE emission for the chat agent.

``render_table`` returns its grid in ``extra_kwargs.table_data``. On voice the
publish path forwards it to LiveKit; on chat the agent has to emit a dedicated
``table_data`` event or the frontend never draws the card. These tests cover
``table_card_events``, the chat-side counterpart of ``map_card_events``.

Unlike map / target-list cards, a turn may legitimately produce SEVERAL tables
(two lists asked for in one question), so every distinct table in the run is
emitted, in order, rather than only the last.

Run with:
  src/.venv/bin/python -m pytest tests/unit/workflow/test_table_card_emission.py -v
"""

import copy
import inspect
import sys
from pathlib import Path

import pytest

src_path = Path(__file__).resolve().parents[3] / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from control_plane.agent.streaming import (  # noqa: E402
    table_card_events as _table_card_events,
)

pytestmark = pytest.mark.unit


def _tool_msg(table_data=None):
    """Serialized tool message (messages_to_dict shape)."""
    additional_kwargs = {}
    if table_data is not None:
        additional_kwargs["table_data"] = table_data
    return {"type": "tool", "data": {"additional_kwargs": additional_kwargs}}


_TABLE_A = {
    "columns": [{"key": "customer", "label": "Customer"}],
    "rows": [{"customer": "Southern Cancer Center"}],
    "title": "Your IO super summaries",
}
_TABLE_B = {
    "columns": [{"key": "name", "label": "Name"}],
    "rows": [{"name": "Dr A"}],
    "title": "Your DEP targets",
}


class TestTableCardEvents:
    def test_envelope_fields_and_payload_passthrough(self):
        (event,) = _table_card_events([_tool_msg(_TABLE_A)], "sess_1", "run_1")
        assert event["event_type"] == "table_data"
        assert event["session_id"] == "sess_1"
        assert event["run_id"] == "run_1"
        assert isinstance(event["timestamp"], int)
        # Unchanged: the frontend card consumes the payload verbatim.
        assert event["table_data"] == _TABLE_A

    def test_the_event_does_not_alias_the_persisted_message(self):
        """Mutating the event (bus, later step) must not rewrite the tool message
        that is persisted to session history."""
        msg = _tool_msg(copy.deepcopy(_TABLE_A))
        (event,) = _table_card_events([msg], "s", "r")
        event["table_data"]["rows"].append({"customer": "mutated"})
        assert msg["data"]["additional_kwargs"]["table_data"] == _TABLE_A

    def test_every_distinct_table_in_the_turn_is_emitted_in_order(self):
        events = _table_card_events(
            [_tool_msg(_TABLE_A), _tool_msg(_TABLE_B)], "s", "r"
        )
        assert [e["table_data"]["title"] for e in events] == [
            "Your IO super summaries",
            "Your DEP targets",
        ]

    def test_an_identical_table_is_emitted_once(self):
        """The model re-calling render_table with the same rows must not draw two
        cards."""
        events = _table_card_events(
            [_tool_msg(_TABLE_A), _tool_msg(dict(_TABLE_A))], "s", "r"
        )
        assert len(events) == 1

    def test_non_tool_and_tableless_messages_are_ignored(self):
        msgs = [
            {"type": "ai", "data": {"additional_kwargs": {"table_data": _TABLE_A}}},
            {"type": "human", "data": {}},
            _tool_msg(None),
            {"type": "tool", "data": {}},
        ]
        assert _table_card_events(msgs, "s", "r") == []

    @pytest.mark.parametrize("bad", [{}, [], "rows", 3])
    def test_empty_or_malformed_payloads_are_ignored(self, bad):
        msg = {"type": "tool", "data": {"additional_kwargs": {"table_data": bad}}}
        assert _table_card_events([msg], "s", "r") == []

    def test_this_run_scoping_excludes_a_prior_table(self):
        """The caller passes ``messages_dict[len(all_messages):]``; a table from an
        earlier turn in the prefix must not be re-emitted."""
        prior = _tool_msg(_TABLE_A)
        current = _tool_msg(_TABLE_B)
        all_messages = [{"type": "human", "data": {}}, prior]
        new = (all_messages + [current])[len(all_messages) :]
        (event,) = _table_card_events(new, "s", "r")
        assert event["table_data"]["title"] == "Your DEP targets"

    def test_empty_input(self):
        assert _table_card_events([], "s", "r") == []


class TestTheAgentActuallyPublishesThem:
    """The helper is pure; deleting its call site would pass every test above and
    the card would silently stop reaching chat."""

    def test_the_orchestration_publishes_table_events(self):
        from control_plane.agent import streaming
        from control_plane.agent.orchestration import AgentOrchestration

        assert "table_card_events(" in inspect.getsource(streaming.card_events)
        src = inspect.getsource(AgentOrchestration.run)
        assert "card_events(new_messages_dict" in src
        assert "store.publish" in src.split("card_events(new_messages_dict")[1][:200]


class TestVoiceSessionsDoNotGetTheChatTable:
    """voice ``get_analysis`` re-enters a chat agent with session_type="voice". The
    table card cannot reach the voice overlay from there (it listens on the LiveKit
    ui_action publish path, not the SSE bus), and the agent must answer in prose
    because get_analysis strips markdown. So the tool is not bound for voice."""

    def test_render_table_is_stripped_for_voice_sessions(self):
        from control_plane.agent.tools.registry import (
            tools_for_session_type as _tools_for_session,
        )

        class _T:
            def __init__(self, name):
                self.name = name

        tools = [_T("get_hcp_info"), _T("render_table"), _T("render_chart")]
        assert [t.name for t in _tools_for_session(tools, "voice")] == [
            "get_hcp_info",
            "render_chart",
        ]

    @pytest.mark.parametrize("session_type", ["text", "chat", ""])
    def test_chat_sessions_keep_it(self, session_type):
        from control_plane.agent.tools.registry import (
            tools_for_session_type as _tools_for_session,
        )

        class _T:
            name = "render_table"

        assert len(_tools_for_session([_T()], session_type)) == 1

    def test_the_get_analysis_suffix_tells_the_inner_agent_to_answer_in_prose(self):
        from control_plane.features.voice.services.get_analysis import (
            GetAnalysisService,
        )

        style = GetAnalysisService._VOICE_ANSWER_STYLE
        assert "render_table" in style
        assert "prose" in style
