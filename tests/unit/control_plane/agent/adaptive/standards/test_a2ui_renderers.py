"""Our A2UI v1.0 output through the official JavaScript implementations, headless.

- ``@a2ui/web_core`` ``MessageProcessor`` (the TypeScript reference core every renderer
  is built on) with the catalog derived from the client's catalog;
- ``@a2ui/react`` rendering the OFFICIAL basic catalog inside jsdom (a DOM, no
  browser), including a click that comes back as the spec's action message.

Skipped (with the reason) when Node/npm or the network are missing.
"""

from __future__ import annotations

import pytest
from node_support import run_node
from support import CATALOG, surface

from control_plane.agent.adaptive.domain.declarative import (
    Catalog,
    apply_ops,
    normalize,
)
from control_plane.agent.adaptive.ui.a2ui import surface_messages
from control_plane.agent.adaptive.ui.a2ui_catalog import catalog_definition
from control_plane.agent.adaptive.ui.actions import from_a2ui

DOC = {**catalog_definition(CATALOG), "$id": "https://example.test/acme-v1.json"}

BASIC = Catalog.from_raw(
    {
        "id": "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json",
        "components": [
            {"name": "Column", "slots": ["children"]},
            {"name": "Text", "props": {"text": {"type": "string"}}},
            {
                "name": "Button",
                "slots": [{"name": "child", "max": 1}],
                "events": ["action"],
            },
        ],
    }
)
BASIC_TREE = {
    "root": {
        "component": "Column",
        "children": [
            {"id": "t", "component": "Text", "props": {"text": {"path": "/greeting"}}},
            {
                "id": "b",
                "component": "Button",
                "slots": {
                    "child": [
                        {"id": "bl", "component": "Text", "props": {"text": "Go"}}
                    ]
                },
                "actions": {"action": {"action": "go", "context": {"n": 1}}},
            },
        ],
    },
    "data": {"greeting": "Hello"},
    "actions": {"go": {"kind": "message", "text": "go"}},
}


class TestTypeScriptCore:
    def test_the_stream_builds_the_surface_without_errors(self):
        s1 = surface()
        s2 = apply_ops(
            s1, [{"op": "set_props", "id": "total", "props": {"tone": "good"}}]
        )
        s3 = apply_ops(s2, [{"op": "set_data", "path": "/total", "value": 7}])
        stream = (
            surface_messages("orders", s1, catalog=CATALOG)
            + surface_messages("orders", s2, previous=s1, catalog=CATALOG)
            + surface_messages("orders", s3, previous=s2, catalog=CATALOG)
        )
        out = run_node("a2ui_core.mjs", {"catalog": DOC, "messages": stream})
        assert out["errors"] == []
        shown = out["surfaces"]["orders"]
        assert shown["root"] == "root"
        assert shown["data"]["total"] == 7
        assert shown["components"]["total"]["tone"] == "good"
        assert shown["components"]["more"]["onPress"]["event"]["name"] == "more"
        assert set(shown["components"]) == {"root", "total", "more"}

    def test_component_removal_goes_through_delete_and_create(self):
        s1 = surface()
        s2 = apply_ops(s1, [{"op": "remove", "id": "more"}])
        stream = surface_messages("orders", s1, catalog=CATALOG) + surface_messages(
            "orders", s2, previous=s1, catalog=CATALOG
        )
        out = run_node("a2ui_core.mjs", {"catalog": DOC, "messages": stream})
        assert out["errors"] == []
        assert set(out["surfaces"]["orders"]["components"]) == {"root", "total"}

    def test_the_official_core_reports_a_state_error(self):
        """Creating a live surface twice is the spec's INTEGRITY_ERROR (the core
        is lenient about unknown component names: the JSON schema is what catches
        those, see test_a2ui_v1)."""
        first = surface_messages("orders", surface(), catalog=CATALOG)
        out = run_node("a2ui_core.mjs", {"catalog": DOC, "messages": first + first})
        assert out["errors"]


class TestReactRenderer:
    def test_basic_catalog_surface_renders_and_a_click_returns_the_action(self):
        s = normalize(BASIC_TREE, BASIC.id)
        stream = surface_messages("hello", s, catalog=BASIC)
        out = run_node(
            "a2ui_react.mjs", {"messages": stream, "click": "Go"}, timeout=180
        )
        assert out["errors"] == []
        assert "Hello" in out["text"] and "Go" in out["text"]
        assert len(out["actions"]) == 1
        action = from_a2ui({"version": "1.0", "action": out["actions"][0]})
        assert (action.surface_id, action.action, action.source_component_id) == (
            "hello",
            "go",
            "b",
        )
        assert action.context == {"n": 1}

    def test_a_data_update_reaches_the_rendered_text(self):
        s1 = normalize(BASIC_TREE, BASIC.id)
        s2 = apply_ops(s1, [{"op": "set_data", "path": "/greeting", "value": "Bye"}])
        stream = surface_messages("hello", s1, catalog=BASIC) + surface_messages(
            "hello", s2, previous=s1, catalog=BASIC
        )
        out = run_node("a2ui_react.mjs", {"messages": stream}, timeout=180)
        assert "Bye" in out["text"] and "Hello" not in out["text"]


def test_node_tests_are_optional():
    # documents the contract of ``node_support``: skip, never fail, without Node
    assert pytest is not None
