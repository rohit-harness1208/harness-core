"""A2UI v1.0 against its primary sources (see ``fixtures/SOURCE.md``).

1. The harness (python-jsonschema over the vendored official schemas) reaches the
   official conformance verdicts (``cases/*.json``, run by the project with ajv).
2. The catalog we derive from the client's catalog is a valid v1.0 catalog definition.
3. Every message the adapter emits validates against the official
   ``agent_to_renderer.json`` with that catalog (and, for a basic-catalog client,
   with the OFFICIAL basic catalog), and the official reference implementation
   (``a2ui-core``, the project's Python SDK ``MessageProcessor``) accepts the stream and
   ends in the surface we meant.
"""

from __future__ import annotations

import json
from pathlib import Path

import a2ui_schema as official
import pytest
from a2ui.core.catalog import Catalog as OfficialCatalog
from a2ui.core.exceptions import A2uiError
from a2ui.core.processing import MessageProcessor
from support import CATALOG, TREE, surface

from control_plane.agent.adaptive.domain.declarative import (
    Catalog,
    apply_ops,
    normalize,
)
from control_plane.agent.adaptive.ui.a2ui import (
    A2UI_VERSION,
    delete_message,
    dynamic,
    surface_messages,
)
from control_plane.agent.adaptive.ui.a2ui_catalog import catalog_definition
from control_plane.agent.adaptive.ui.actions import from_a2ui

CASES = sorted((official.FIXTURES / "cases").glob("*.json"))


def kinds(messages):
    return [next(k for k in m if k != "version") for m in messages]


def processor(doc, messages):
    cat = OfficialCatalog.from_json({**doc, "$id": "https://example.test/c.json"})
    proc = MessageProcessor(catalogs=[cat])
    proc.process_messages(messages)
    return proc


GENERATED = catalog_definition(CATALOG)


class TestHarnessMatchesTheOfficialRunner:
    def test_official_conformance_cases_give_the_same_verdicts(self):
        total = agree = 0
        disagreements = []
        for path in CASES:
            suite = json.loads(path.read_text())
            catalog = (
                json.loads((official.FIXTURES / suite["catalog"]).read_text())
                if suite.get("catalog")
                else None
            )
            for case in suite["tests"]:
                total += 1
                found = official.errors(
                    case["data"], suite.get("schema", "agent_to_renderer.json"), catalog
                )
                if (not found) == case.get("valid", True):
                    agree += 1
                else:
                    disagreements.append(case["description"])
        assert total == 175
        assert not disagreements, disagreements
        assert agree == 175

    def test_the_harness_rejects_what_v1_forbids(self):
        ok = {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "s",
                "components": [{"id": "root", "component": "Text", "text": "hi"}],
            },
        }
        assert official.errors(ok) == []
        with_theme = json.loads(json.dumps(ok))
        with_theme["createSurface"]["theme"] = {"primaryColor": "#fff"}
        assert official.errors(with_theme)
        old_binding = json.loads(json.dumps(ok))
        old_binding["createSurface"]["components"][0]["text"] = {"path": "/x"}
        assert official.errors(old_binding)
        old_version = {**ok, "version": "v0.9.1"}
        assert official.errors(old_version)


class TestDerivedCatalog:
    def test_is_a_valid_catalog_definition(self):
        assert official.errors(GENERATED, "catalog_definition.json") == []
        assert set(GENERATED["components"]) == set(CATALOG.names)
        assert GENERATED["protocolVersion"] == "1.0"

    def test_the_reference_sdk_loads_it(self):
        cat = OfficialCatalog.from_json({**GENERATED, "$id": "https://x.test/c.json"})
        assert cat.id == "acme-v1"

    def test_it_constrains_props_like_our_validation_does(self):
        def msg(**props):
            return {
                "version": "1.0",
                "createSurface": {
                    "surfaceId": "s",
                    "components": [
                        {"id": "root", "component": "Stat", "label": "x", **props}
                    ],
                },
            }

        assert official.errors(msg(tone="good"), catalog=GENERATED) == []
        assert official.errors(msg(tone="loud"), catalog=GENERATED)  # enum
        assert official.errors(msg(value="12"), catalog=GENERATED)  # number
        assert official.errors(msg(value={"@path": "/v"}), catalog=GENERATED) == []
        assert official.errors(msg(nope=1), catalog=GENERATED)  # unknown prop
        assert official.errors(msg(positive=True), catalog=GENERATED) == []


class TestOurMessagesAreValid:
    def check(self, messages, catalog=GENERATED):
        for message in messages:
            assert official.errors(message, catalog=catalog) == [], message

    def test_first_version_is_one_create_surface_with_components_and_data(self):
        s1 = surface()
        messages = surface_messages("orders", s1, catalog=CATALOG)
        assert kinds(messages) == ["createSurface"]
        body = messages[0]["createSurface"]
        assert messages[0]["version"] == A2UI_VERSION == "1.0"
        assert body["catalogId"] == "acme-v1"
        assert body["dataModel"] == {"total": 42, "region": "west"}
        by_id = {c["id"]: c for c in body["components"]}
        assert by_id["root"]["children"] == ["total", "more"]
        assert by_id["total"]["value"] == {"@path": "/total"}
        assert by_id["more"]["onPress"] == {
            "event": {"name": "more", "context": {"region": {"@path": "/region"}}}
        }
        assert "theme" not in body
        self.check(messages)

    def test_incremental_updates_and_the_reference_renderer_follows(self):
        s1 = surface()
        s2 = apply_ops(
            s1, [{"op": "set_props", "id": "total", "props": {"tone": "good"}}]
        )
        s3 = apply_ops(s2, [{"op": "set_data", "path": "/total", "value": 7}])
        first = surface_messages("orders", s1, catalog=CATALOG)
        second = surface_messages("orders", s2, previous=s1, catalog=CATALOG)
        third = surface_messages("orders", s3, previous=s2, catalog=CATALOG)
        assert kinds(second) == ["updateComponents"]
        assert [c["id"] for c in second[0]["updateComponents"]["components"]] == [
            "total"
        ]
        assert kinds(third) == ["updateDataModel"]
        self.check(first + second + third)
        proc = processor(GENERATED, first + second + third)
        shown = proc.model.get_surface("orders")
        assert shown.root_id == "root"
        assert shown.data_model.get("/total") == 7
        total = shown.components_model.get("total")
        assert total.properties["tone"] == "good"
        assert set(shown.components_model.keys) == {"root", "total", "more"}

    def test_removing_a_component_recreates_the_surface(self):
        s1 = surface()
        s2 = apply_ops(s1, [{"op": "remove", "id": "more"}])
        messages = surface_messages("orders", s2, previous=s1, catalog=CATALOG)
        assert kinds(messages) == ["deleteSurface", "createSurface"]
        self.check(messages)
        proc = processor(
            GENERATED, surface_messages("orders", s1, catalog=CATALOG) + messages
        )
        shown = proc.model.get_surface("orders")
        assert set(shown.components_model.keys) == {"root", "total"}

    def test_creating_twice_is_refused_by_the_reference_renderer(self):
        first = surface_messages("orders", surface(), catalog=CATALOG)
        with pytest.raises(A2uiError):
            processor(GENERATED, first + first)

    def test_delete_message_is_valid(self):
        assert official.errors(delete_message("orders"), catalog=GENERATED) == []

    def test_single_slot_is_one_component_id(self):
        tree = {
            "root": {
                "component": "Split",
                "slots": {
                    "left": [{"id": "l", "component": "Stat", "props": {"label": "a"}}]
                },
            }
        }
        messages = surface_messages("x", normalize(tree, "acme-v1"), catalog=CATALOG)
        root = messages[0]["createSurface"]["components"][0]
        assert root["left"] == "l"
        self.check(messages)

    def test_every_prop_type_and_nested_binding(self):
        tree = {
            "root": {
                "component": "Table",
                "props": {
                    "rows": [{"@raw": 1, "n": {"path": "/n"}}],
                    "meta": {"title": {"path": "/t"}, "@at": "literal"},
                    "extra": {"path": "/n"},
                    "count": 3,
                },
            },
            "data": {"n": 1, "t": "T"},
        }
        s = normalize(tree, "acme-v1")
        messages = surface_messages("t", s, catalog=CATALOG)
        root = messages[0]["createSurface"]["components"][0]
        assert root["rows"] == [{"@@raw": 1, "n": {"@path": "/n"}}]
        assert root["meta"] == {"title": {"@path": "/t"}, "@@at": "literal"}
        assert root["extra"] == {"@path": "/n"}
        self.check(messages)
        processor(GENERATED, messages)

    def test_dynamic_leaves_scalars_alone(self):
        assert dynamic(3) == 3 and dynamic("a") == "a" and dynamic(None) is None

    def test_a_client_with_the_basic_catalog_is_valid_against_the_official_one(self):
        """The surface model written against names the basic catalog defines."""
        basic = Catalog.from_raw(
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
        tree = {
            "root": {
                "component": "Column",
                "children": [
                    {
                        "id": "t",
                        "component": "Text",
                        "props": {"text": {"path": "/greeting"}},
                    },
                    {
                        "id": "b",
                        "component": "Button",
                        "slots": {
                            "child": [
                                {
                                    "id": "bl",
                                    "component": "Text",
                                    "props": {"text": "Go"},
                                }
                            ]
                        },
                        "actions": {"action": {"action": "go", "context": {"n": 1}}},
                    },
                ],
            },
            "data": {"greeting": "Hello"},
            "actions": {"go": {"kind": "message", "text": "go"}},
        }
        s = normalize(tree, basic.id)
        messages = surface_messages("hello", s, catalog=basic)
        for message in messages:
            assert official.errors(message, catalog=official.basic_catalog()) == []
        cat = OfficialCatalog.from_json(official.basic_catalog())
        proc = MessageProcessor(catalogs=[cat])
        proc.process_messages(messages)
        shown = proc.model.get_surface("hello")
        assert shown.data_model.get("/greeting") == "Hello"
        assert set(shown.components_model.keys) == {"root", "t", "b", "bl"}


class TestClientToAgent:
    def test_an_official_action_message_maps_to_ui_action(self):
        message = {
            "version": "1.0",
            "action": {
                "name": "more",
                "surfaceId": "orders",
                "sourceComponentId": "more",
                "timestamp": "2026-02-02T15:17:00Z",
                "context": {"region": "west"},
            },
        }
        assert official.errors(message, "renderer_to_agent.json") == []
        action = from_a2ui(message)
        assert (action.surface_id, action.action, action.context) == (
            "orders",
            "more",
            {"region": "west"},
        )
        assert action.source_component_id == "more"


def test_the_vendored_license_is_recorded():
    text = (Path(official.FIXTURES) / "LICENSE").read_text()
    assert "Apache License" in text
    assert "a2ui_v1_0" in (official.FIXTURES.parent / "SOURCE.md").read_text()


def test_the_surface_fixture_is_the_documented_one():
    assert TREE["root"]["component"] == "Card"
