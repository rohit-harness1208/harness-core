"""Copied from ``tests/unit/workflow/test_publish_ui_action.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

"""Unit tests for the tenant-agnostic voice publish/ui_action shim
(``_build_publish_events`` in ``control_plane.agent.tools.voice``).

The shim turns a tool result's ``extra_kwargs`` chart_data / map_card payloads
into vox ``publish`` entries on the ``ui_action`` LiveKit topic, which the
frontend voice overlay renders as live cards.
"""

from control_plane.agent.tools.voice import (
    _build_publish_events,
)


def test_no_extra_kwargs_returns_empty():
    assert _build_publish_events(None) == []
    assert _build_publish_events({}) == []
    assert _build_publish_events("not-a-dict") == []


def test_chart_data_becomes_publish_entry():
    chart = {
        "chart_type": "SimpleLineChart",
        "title": "Rx trend",
        "data": [{"name": "Jan", "qty": 3}],
    }
    events = _build_publish_events({"tool_display_name": "X", "chart_data": chart})
    assert events == [
        {
            "topic": "ui_action",
            "reliable": True,
            "payload": {"type": "chart_data", "content": chart},
        }
    ]


def test_map_card_becomes_publish_entry():
    card = {"type": "territory_map", "pins": []}
    events = _build_publish_events({"map_card": card})
    assert len(events) == 1
    assert events[0]["topic"] == "ui_action"
    assert events[0]["payload"] == {"type": "map_card", "content": card}


def test_both_payloads_produce_two_entries():
    events = _build_publish_events(
        {
            "chart_data": {"chart_type": "Bar", "title": None, "data": [{"name": "a"}]},
            "map_card": {
                "type": "hcp_detail",
                "pin_id": "hcp:1",
                "provider_id": "1",
                "name": "Dr X",
            },
        }
    )
    types = sorted(e["payload"]["type"] for e in events)
    assert types == ["chart_data", "map_card"]


def test_empty_or_non_dict_payload_is_skipped():
    # empty dict / non-dict content must not produce a publish entry
    assert _build_publish_events({"chart_data": {}}) == []
    assert _build_publish_events({"map_card": None}) == []
    assert _build_publish_events({"chart_data": "oops"}) == []


def test_unrelated_extra_kwargs_keys_ignored():
    # tool_display_name / tool_details etc. never publish
    assert _build_publish_events({"tool_display_name": "X", "tool_details": None}) == []
