"""Copied from ``tests/unit/workflow/test_voice_ui_publish.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

"""
The voice custom-UI contract: a tool result carrying a UI payload must reach
the LiveKit ``ui_action`` topic.

ClientA voice runs on **voice-vendor** (confirmed in dev logs:
``acme_vox_provider: Creating voice-vendor room → …/api/rooms/create →
status=200``), and vox is what forwards ``response["publish"]``. The same
payload sent to a VAPI-driven call would be dropped as an unknown key — so
this contract is only live because of the provider, not because of anything
tenant-specific.

``_build_publish_events`` is deliberately tenant-agnostic — it keys on
``extra_kwargs`` alone, never on tenant or tool name — which is why ClientA gets
this for free once its tools emit the payloads. These tests pin that: the
the payload keys, the topic name, and the guarantee that publishing is
strictly additive so the transcript-enrichment path is unaffected.
"""

import sys
from pathlib import Path

_src = Path(__file__).resolve().parents[3] / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from control_plane.agent.tools.voice import (  # noqa: E402
    _UI_ACTION_TOPIC,
    _UI_PAYLOAD_KEYS,
    _build_publish_events,
)


def test_the_payload_keys_are_the_contract():
    """The FE overlay switches on payload.type, so these mappings are a wire
    contract with the frontend — renaming one silently stops a card rendering.

    Exact equality on purpose: adding a key means the overlay needs a matching
    case, and an unmatched type is dropped with only a console warning. So a new
    entry here has to be a deliberate edit paired with an FE change, never a
    silent append.

    ``table_data`` was added for ``render_table``. The backend publishes it today
    on voice; chat gets the same payload as an SSE event instead.
    """
    assert _UI_PAYLOAD_KEYS == {
        "chart_data": "chart_data",
        "map_card": "map_card",
        "target_list_card": "target_list",
        "table_data": "table_data",
    }
    assert _UI_ACTION_TOPIC == "ui_action"


def test_chart_data_publishes():
    events = _build_publish_events({"chart_data": {"type": "bar", "data": [1]}})
    assert len(events) == 1
    assert events[0]["topic"] == "ui_action"
    assert events[0]["payload"]["type"] == "chart_data"
    assert events[0]["reliable"] is True


def test_map_card_publishes():
    events = _build_publish_events({"map_card": {"pins": []}})
    assert [e["payload"]["type"] for e in events] == ["map_card"]


def test_content_is_passed_through_verbatim():
    """The FE renders it directly, so any reshaping here would break props."""
    card = {"pins": [{"lat": 1.0, "lng": 2.0}], "directive": "focus"}
    assert _build_publish_events({"map_card": card})[0]["payload"]["content"] is card


def test_a_result_with_no_ui_payload_publishes_nothing():
    """Most tools return only text; they must not emit an empty card event."""
    assert _build_publish_events({"tool_display_name": "Wizard"}) == []
    assert _build_publish_events({}) == []
    assert _build_publish_events(None) == []


def test_empty_payloads_are_not_published():
    """An empty dict means the tool found nothing to draw — publishing it would
    blank or error the overlay rather than leave the previous card alone."""
    assert _build_publish_events({"map_card": {}}) == []
    assert _build_publish_events({"chart_data": None}) == []


def test_multiple_payloads_each_publish():
    events = _build_publish_events({"chart_data": {"a": 1}, "map_card": {"b": 2}})
    assert {e["payload"]["type"] for e in events} == {"chart_data", "map_card"}
