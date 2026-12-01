"""Copied from ``tests/unit/workflow/test_map_card_emission.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

"""Unit tests for Agent G — Smart Routing chat wiring + ``map_card`` emission.

Covers the three pieces (once in the old ``agent.py``, now the agent harness's):

* ``map_card_events`` — one ``map_card`` SSE event per turn (the last tool's
  card wins), this-run scoped (a prior-run card is NOT re-emitted), payload
  passed through unchanged.
* ``coords_from_metadata`` — parse rep lat/lng (+ ``lat``/``lng``
  aliases) from chat session metadata; graceful ``(None, None)`` when absent.
* the chat tool runner's injection — the 4 Smart Routing tools receive
  ``user_id``; the territory/route tools also receive ``latitude`` /
  ``longitude``; missing coords stay ``None`` (no exception). The tools'
  declarations are the client pack's (Gene's legacy table names all four, as
  the old agent did).

Run with:
  src/.venv/bin/python -m pytest tests/unit/workflow/test_map_card_emission.py -v
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

src_path = Path(__file__).resolve().parents[3] / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from control_plane.agent.context.builder import build_context  # noqa: E402
from control_plane.agent.domain.requests import RunRequest  # noqa: E402
from control_plane.agent.streaming import (  # noqa: E402
    map_card_events as _map_card_events,
)
from control_plane.agent.streaming import (  # noqa: E402
    target_list_card_events as _target_list_card_events,
)
from control_plane.agent.tools.langchain import LangChainTool  # noqa: E402
from control_plane.agent.tools.location import (  # noqa: E402
    coords_from_metadata as _coords_from_session_metadata,
)
from control_plane.agent.tools.runner import ToolRunner  # noqa: E402
from control_plane.clients.gene.legacy_providers import _chat_needs  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.anyio]


@pytest.fixture
def anyio_backend():
    """Pin async tests to the asyncio backend only (repo convention)."""
    return "asyncio"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _tool_msg(map_card=None):
    """Build a serialized tool message (messages_to_dict shape)."""
    additional_kwargs = {}
    if map_card is not None:
        additional_kwargs["map_card"] = map_card
    return {"type": "tool", "data": {"additional_kwargs": additional_kwargs}}


def _target_list_tool_msg(target_list_card=None):
    """Build a serialized tool message carrying a target_list_card."""
    additional_kwargs = {}
    if target_list_card is not None:
        additional_kwargs["target_list_card"] = target_list_card
    return {"type": "tool", "data": {"additional_kwargs": additional_kwargs}}


# ---------------------------------------------------------------------------
# _coords_from_session_metadata
# ---------------------------------------------------------------------------
class TestCoordsFromSessionMetadata:
    def test_full_keys(self):
        lat, lng = _coords_from_session_metadata(
            {"latitude": 37.4419, "longitude": -122.143}
        )
        assert (lat, lng) == (37.4419, -122.143)

    def test_short_aliases(self):
        lat, lng = _coords_from_session_metadata({"lat": 1, "lng": 2})
        assert (lat, lng) == (1.0, 2.0)
        assert isinstance(lat, float) and isinstance(lng, float)

    def test_full_keys_win_over_aliases(self):
        lat, lng = _coords_from_session_metadata(
            {"latitude": 10.0, "lat": 99.0, "longitude": 20.0, "lng": 99.0}
        )
        assert (lat, lng) == (10.0, 20.0)

    def test_string_coords_coerced(self):
        lat, lng = _coords_from_session_metadata(
            {"latitude": "37.4", "longitude": "-122.1"}
        )
        assert (lat, lng) == (37.4, -122.1)

    def test_garbage_coerces_to_none(self):
        lat, lng = _coords_from_session_metadata(
            {"latitude": "nope", "longitude": None}
        )
        assert (lat, lng) == (None, None)

    @pytest.mark.parametrize("metadata", [{}, None])
    def test_empty_or_none_returns_none(self, metadata):
        assert _coords_from_session_metadata(metadata) == (None, None)

    @pytest.mark.parametrize("metadata", ["37.4,-122.1", ["lat", "lng"], 42])
    def test_non_dict_metadata_degrades_gracefully(self, metadata):
        # A malformed session payload must not raise mid tool-injection.
        assert _coords_from_session_metadata(metadata) == (None, None)


# ---------------------------------------------------------------------------
# _map_card_events
# ---------------------------------------------------------------------------
class TestMapCardEvents:
    def test_one_card_per_turn_last_wins(self):
        # One question must render ONE map card. If several tools in the turn
        # each carry a card, only the LAST is emitted (most recent/specific).
        card_a = {"type": "territory_map", "pins": [{"pin_id": "site:1"}]}
        card_b = {"type": "itinerary", "stops": []}
        events = _map_card_events(
            [_tool_msg(card_a), _tool_msg(card_b)], "sess_1", "run_1"
        )
        assert len(events) == 1
        # Payload passes through UNCHANGED (same object identity, not a copy).
        assert events[0]["map_card"] is card_b

    def test_event_envelope_fields(self):
        card = {"type": "hcp_detail", "pin_id": "hcp:7283663"}
        (event,) = _map_card_events([_tool_msg(card)], "sess_1", "run_1")
        assert event["event_type"] == "map_card"
        assert event["session_id"] == "sess_1"
        assert event["run_id"] == "run_1"
        assert isinstance(event["timestamp"], int)
        assert event["map_card"] == card

    def test_non_tool_and_cardless_messages_ignored(self):
        msgs = [
            {"type": "ai", "data": {"additional_kwargs": {"map_card": {"x": 1}}}},
            {"type": "human", "data": {}},
            _tool_msg(None),  # tool message, no map_card
            {"type": "tool", "data": {}},  # tool message, no additional_kwargs
        ]
        assert _map_card_events(msgs, "s", "r") == []

    def test_this_run_scoping_excludes_prior_card(self):
        # Replicates the run_with_streaming slice: new_messages_dict =
        # messages_dict[len(all_messages):]. A prior-run card in the prefix must
        # NOT be re-emitted (the duplicate-card bug the chart code documents).
        prior = _tool_msg({"type": "territory_map", "tag": "prior"})
        current = _tool_msg({"type": "itinerary", "tag": "current"})
        all_messages = [{"type": "human", "data": {}}, prior]
        messages_dict = all_messages + [current]

        new_messages_dict = messages_dict[len(all_messages) :]
        events = _map_card_events(new_messages_dict, "s", "r")

        assert len(events) == 1
        assert events[0]["map_card"]["tag"] == "current"

    def test_empty_input(self):
        assert _map_card_events([], "s", "r") == []


# ---------------------------------------------------------------------------
# _target_list_card_events
# ---------------------------------------------------------------------------
class TestTargetListCardEvents:
    def test_one_card_per_turn_last_wins(self):
        # One question renders ONE target-list card. If several tools in the turn
        # each carry a card (e.g. build then save), only the LAST is emitted.
        card_a = {"count": 20, "saved": False, "rows": [{"name": "Dr A"}]}
        card_b = {"count": 20, "saved": True, "rows": [{"name": "Dr A"}]}
        events = _target_list_card_events(
            [_target_list_tool_msg(card_a), _target_list_tool_msg(card_b)],
            "sess_1",
            "run_1",
        )
        assert len(events) == 1
        # Payload passes through UNCHANGED (same object identity, not a copy).
        assert events[0]["target_list"] is card_b

    def test_event_envelope_fields(self):
        card = {"count": 3, "saved": False, "columns": ["name"], "rows": []}
        (event,) = _target_list_card_events(
            [_target_list_tool_msg(card)], "sess_1", "run_1"
        )
        assert event["event_type"] == "target_list"
        assert event["session_id"] == "sess_1"
        assert event["run_id"] == "run_1"
        assert isinstance(event["timestamp"], int)
        assert event["target_list"] == card

    def test_non_tool_and_cardless_messages_ignored(self):
        msgs = [
            {
                "type": "ai",
                "data": {"additional_kwargs": {"target_list_card": {"x": 1}}},
            },
            {"type": "human", "data": {}},
            _target_list_tool_msg(None),  # tool message, no target_list_card
            {"type": "tool", "data": {}},  # tool message, no additional_kwargs
        ]
        assert _target_list_card_events(msgs, "s", "r") == []

    def test_this_run_scoping_excludes_prior_card(self):
        # Same this-run slice as the chart/map scans: a prior-run card in the
        # prefix must NOT be re-emitted on a follow-up turn.
        prior = _target_list_tool_msg({"tag": "prior", "rows": []})
        current = _target_list_tool_msg({"tag": "current", "rows": []})
        all_messages = [{"type": "human", "data": {}}, prior]
        messages_dict = all_messages + [current]

        new_messages_dict = messages_dict[len(all_messages) :]
        events = _target_list_card_events(new_messages_dict, "s", "r")

        assert len(events) == 1
        assert events[0]["target_list"]["tag"] == "current"

    def test_empty_input(self):
        assert _target_list_card_events([], "s", "r") == []


# ---------------------------------------------------------------------------
# The chat tool runner — chat-path injection
# ---------------------------------------------------------------------------
async def _run_tool_node(
    tool_name, args, session_metadata, provider_user_id="rep@x.com"
):
    """Run one call through the chat tool runner; return the injected args."""
    context = build_context(
        RunRequest(
            message=None,
            tenant_id="gene",
            run_id="run-1",
            provider_user_id=provider_user_id,
            session_metadata=session_metadata,
        )
    )
    captured = {}

    async def fake_ainvoke(tool_args):
        captured["args"] = dict(tool_args)
        return {"context": "ok", "extra_kwargs": {}}

    tool = LangChainTool(
        SimpleNamespace(name=tool_name, ainvoke=fake_ainvoke),
        needs=_chat_needs(tool_name),
    )
    calls = [{"name": tool_name, "args": dict(args), "id": "call-1"}]
    last = SimpleNamespace(tool_calls=calls)
    await ToolRunner().run_calls(calls, [last], context, {tool_name: tool})
    return captured["args"]


class TestToolNodeInjection:
    async def test_query_territory_gets_user_id_and_coords(self):
        injected = await _run_tool_node(
            "query_territory",
            {"intent": "overdue", "radius_miles": 10.0},
            {"latitude": 37.44, "longitude": -122.14},
        )
        assert injected["user_id"] == "rep@x.com"
        assert injected["latitude"] == 37.44
        assert injected["longitude"] == -122.14
        # LLM-provided args are preserved untouched.
        assert injected["intent"] == "overdue"
        assert injected["radius_miles"] == 10.0

    async def test_plan_my_day_gets_user_id_and_coords(self):
        injected = await _run_tool_node(
            "plan_my_day",
            {"max_stops": 5},
            {"lat": 1.0, "lng": 2.0},
        )
        assert injected["user_id"] == "rep@x.com"
        assert injected["latitude"] == 1.0
        assert injected["longitude"] == 2.0
        assert injected["max_stops"] == 5

    async def test_summarize_hcp_gets_user_id_only(self):
        injected = await _run_tool_node(
            "summarize_hcp",
            {"hcp_name": "Dr. Smith"},
            {"latitude": 37.44, "longitude": -122.14},
        )
        assert injected["user_id"] == "rep@x.com"
        # Detail tools resolve by id/email — no location injected.
        assert "latitude" not in injected
        assert "longitude" not in injected
        assert injected["hcp_name"] == "Dr. Smith"

    async def test_summarize_site_gets_user_id_only(self):
        injected = await _run_tool_node(
            "summarize_site",
            {"site_provider_id": "8703618"},
            {"latitude": 37.44, "longitude": -122.14},
        )
        assert injected["user_id"] == "rep@x.com"
        assert "latitude" not in injected
        assert "longitude" not in injected
        assert injected["site_provider_id"] == "8703618"

    async def test_graceful_no_metadata_coords_are_none(self):
        # No options/metadata/coords → injected lat/lng are None, no exception;
        # the tool then returns its "share location" text fallback (no map_card).
        injected = await _run_tool_node(
            "query_territory",
            {"intent": "losing"},
            {},
        )
        assert injected["user_id"] == "rep@x.com"
        assert injected["latitude"] is None
        assert injected["longitude"] is None

    async def test_non_dict_session_metadata_does_not_crash_injection(self):
        # Malformed session_metadata (e.g. a stray string) must not raise during
        # tool-arg injection — lat/lng degrade to None.
        injected = await _run_tool_node(
            "query_territory",
            {"intent": "overdue"},
            "37.4,-122.1",
        )
        assert injected["user_id"] == "rep@x.com"
        assert injected["latitude"] is None
        assert injected["longitude"] is None
