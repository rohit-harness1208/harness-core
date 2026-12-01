"""Declarative UI: the catalog and surface rules, in-place operations, mode
selection, the A2UI and AG-UI adapters, named actions, and a scripted-model end
to end (the agent builds a surface from a catalog through a tool it created,
updates it in place, has an invalid component refused and fixes it)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from conftest import add_spec  # noqa: F401  (fixtures come from conftest)
from test_adaptive_runtime import make_context, run_turn, tool_replies

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.domain.declarative import (
    Catalog,
    DeclarativeError,
    apply_ops,
    canonical,
    normalize,
    resolve_action,
    validate,
)
from control_plane.agent.adaptive.domain.ui_artifact import ArtifactBook
from control_plane.agent.adaptive.prompt import compose
from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.agent.adaptive.ui.a2ui import surface_messages
from control_plane.agent.adaptive.ui.actions import (
    ActionRouter,
    from_a2ui,
    parse_ui_action,
)
from control_plane.agent.adaptive.ui.modes import effective_modes
from control_plane.agent.adaptive.ui.pipeline import UiPipeline
from control_plane.agent.adaptive.wire_agui import (
    A2uiTap,
    AguiEncoder,
    WireOptions,
)
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent

RAW_CATALOG = {
    "id": "acme-v1",
    "components": [
        {
            "name": "Card",
            "props": {"title": {"type": "string", "maxLength": 80}},
            "slots": ["children"],
        },
        {
            "name": "Stat",
            "props": {
                "label": {"type": "string", "required": True},
                "value": {"type": "number"},
                "tone": {"enum": ["neutral", "good", "bad"]},
            },
        },
        {
            "name": "Button",
            "props": {"label": {"type": "string", "required": True}},
            "events": ["onPress"],
        },
        {
            "name": "Split",
            "slots": [{"name": "left", "max": 1}, {"name": "right", "max": 1}],
        },
    ],
}
META = {"design_system": {"tokens": {"text": "#111"}, "catalog": RAW_CATALOG}}
DESIGN = DesignSystem.from_metadata(META)
CATALOG = DESIGN.catalog

SURFACE = {
    "root": {
        "component": "Card",
        "props": {"title": "Orders"},
        "children": [
            {
                "id": "total",
                "component": "Stat",
                "props": {"label": "Total", "value": {"path": "/total"}},
            },
            {
                "id": "more",
                "component": "Button",
                "props": {"label": "More"},
                "actions": {
                    "onPress": {
                        "action": "more",
                        "context": {"region": {"path": "/region"}},
                    }
                },
            },
        ],
    },
    "data": {"total": 42, "region": "west"},
    "actions": {"more": {"kind": "message", "text": "Show {region} detail"}},
}


def surface(**changes):
    out = normalize(SURFACE, "acme-v1")
    out.update(changes)
    return out


def rules(found):
    return sorted({v.rule for v in found})


class TestCatalogAndDesign:
    def test_catalog_is_parsed_from_session_metadata_and_old_shapes_still_work(self):
        assert DESIGN.has_catalog and CATALOG.id == "acme-v1"
        assert CATALOG.get("Stat").prop("tone").enum == ("neutral", "good", "bad")
        assert "Stat" in DESIGN.components  # the react/html guide sees it too
        old = DesignSystem.from_metadata(
            {"design_system": {"tokens": {"a": "#fff"}, "components": ["Card"]}}
        )
        assert old.catalog is None and old.ui_modes is None and not old.has_catalog

    def test_malformed_catalog_degrades_to_none(self):
        for bad in (
            None,
            "x",
            {},
            {"components": []},
            {"components": [3, {"name": ""}]},
        ):
            assert Catalog.from_raw(bad) is None

    def test_the_prompt_lists_the_catalog(self):
        text = compose("base", DESIGN, effective_modes(DESIGN))
        assert "Component catalog 'acme-v1'" in text and "Declarative surfaces" in text
        assert "Stat: label: 'str" not in text and "tone?: 'neutral'" in text


class TestValidation:
    def test_a_good_surface_passes_and_is_canonical(self):
        s = surface()
        assert validate(s, CATALOG) == []
        assert [c["id"] for c in s["components"]][0] == "root"
        assert canonical(s) == canonical(json.loads(canonical(s)))

    def test_unknown_component_and_prop_teach_what_exists(self):
        s = surface()
        s["components"][1]["component"] = "Gauge"
        s["components"][2]["props"]["colour"] = "red"
        found = validate(s, CATALOG)
        assert {"unknown_component", "unknown_prop"} <= set(rules(found))
        assert any("use only" in v.hint and "Stat" in v.hint for v in found)
        assert any("props" in v.hint and "label" in v.hint for v in found)

    def test_type_enum_required_length_and_bindings(self):
        s = surface()
        s["components"][1]["props"] = {"value": "high", "tone": "purple"}
        s["components"][0]["props"]["title"] = "x" * 200
        s["components"][2]["props"] = {"label": {"path": "/missing"}}
        assert set(rules(validate(s, CATALOG))) >= {
            "prop_type",
            "prop_enum",
            "missing_prop",
            "prop_length",
            "binding_path",
        }

    @pytest.mark.parametrize(
        "text",
        [
            "<script>alert(1)</script>",
            "<b>hi</b>",
            "javascript:alert(1)",
            "see https://evil.example.com/x",
            "<img src=x onerror=alert(1)>",
            "data:text/html;base64,AAAA",
        ],
    )
    def test_no_executable_or_external_content(self, text):
        s = surface()
        s["components"][0]["props"]["title"] = text
        assert validate(s, CATALOG), text

    def test_plain_text_with_symbols_is_fine(self):
        s = surface()
        s["components"][0]["props"]["title"] = "Revenue < 5% & a > b, 100% (Q3)"
        assert validate(s, CATALOG) == []

    def test_structure_rules(self):
        s = surface()
        s["components"].append(
            {
                "id": "lost",
                "component": "Stat",
                "props": {"label": "x"},
                "slots": {},
                "actions": {},
            }
        )
        assert "surface_orphan" in rules(validate(s, CATALOG))
        s = surface()
        s["components"][0]["slots"]["children"].append("nope")
        assert "surface_ref" in rules(validate(s, CATALOG))
        s = surface()
        s["components"][0]["slots"]["children"].append("total")
        assert "surface_ref" in rules(validate(s, CATALOG))  # placed twice
        s = surface()
        s["components"][1]["slots"] = {"children": ["more"]}  # Stat takes no slots
        assert "unknown_slot" in rules(validate(s, CATALOG))

    def test_slot_max_and_unknown_fields(self):
        s = normalize(
            {
                "root": {
                    "component": "Split",
                    "slots": {
                        "left": [
                            {"component": "Stat", "props": {"label": "a"}},
                            {"component": "Stat", "props": {"label": "b"}},
                        ]
                    },
                }
            },
            "acme-v1",
        )
        assert "surface_slot" in rules(validate(s, CATALOG))
        s = surface()
        s["components"][1]["style"] = {"color": "red"}
        assert "unknown_field" in rules(validate(s, CATALOG))

    def test_depth_nodes_and_size_are_bounded(self):
        node = {"component": "Card", "props": {}}
        tree = node
        for _ in range(12):
            child = {"component": "Card", "props": {}}
            tree["children"] = [child]
            tree = child
        assert "surface_depth" in rules(
            validate(normalize({"root": node}, "c"), CATALOG)
        )
        wide = {
            "root": {
                "component": "Card",
                "children": [
                    {"component": "Stat", "props": {"label": "x"}} for _ in range(250)
                ],
            }
        }
        assert "surface_size" in rules(validate(normalize(wide, "c"), CATALOG))
        big = surface(data={"rows": ["x" * 1000] * 30})
        assert "surface_size" in rules(validate(big, CATALOG))

    def test_actions_events_and_forbidden_targets(self):
        s = surface()
        s["components"][2]["actions"]["onHover"] = {"action": "more"}
        s["components"][2]["actions"]["onPress"] = {"action": "ghost"}
        assert {"unknown_event", "unknown_action"} <= set(rules(validate(s, CATALOG)))
        s = surface(actions={"go": {"kind": "tool", "tool": "tool", "args": {}}})
        assert "surface_action" in rules(validate(s, CATALOG, tools=["tool", "a"]))
        s = surface(actions={"go": {"kind": "tool", "tool": "ghost"}})
        assert "surface_action" in rules(validate(s, CATALOG, tools=["a"]))
        s = surface(
            actions={"more": {"kind": "message", "text": "x", "approval_id": "1"}}
        )
        assert "surface_action" in rules(validate(s, CATALOG))

    def test_bad_inputs_are_teaching_errors(self):
        for raw in ("not json", 5, {}, {"root": {}, "junk": 1}):
            with pytest.raises(DeclarativeError):
                normalize(raw)


class TestOperations:
    def ops(self, ops, s=None):
        return apply_ops(s or surface(), ops)

    def test_set_props_add_remove_replace_and_ids(self):
        out = self.ops(
            [
                {
                    "op": "set_props",
                    "id": "total",
                    "props": {"tone": "good", "label": None},
                }
            ]
        )
        assert out["components"][1]["props"] == {
            "value": {"path": "/total"},
            "tone": "good",
        }
        out = self.ops(
            [
                {
                    "op": "add",
                    "parent": "root",
                    "index": 0,
                    "node": {"component": "Stat", "props": {"label": "New"}},
                }
            ]
        )
        assert out["components"][0]["slots"]["children"][0].startswith("n")
        assert validate(out, CATALOG) == []
        out = self.ops([{"op": "remove", "id": "more"}])
        assert "more" not in {c["id"] for c in out["components"]}
        assert out["components"][0]["slots"]["children"] == ["total"]
        out = self.ops(
            [
                {
                    "op": "replace",
                    "id": "total",
                    "node": {"component": "Stat", "props": {"label": "T2"}},
                }
            ]
        )
        replaced = next(c for c in out["components"] if c["id"] == "total")
        assert replaced["props"]["label"] == "T2"
        assert validate(out, CATALOG) == []
        # input untouched
        assert surface()["components"][1]["props"]["label"] == "Total"

    def test_data_and_bind_result(self):
        out = self.ops([{"op": "set_data", "path": "/a/b", "value": 3}])
        assert out["data"]["a"]["b"] == 3
        out = apply_ops(
            surface(),
            [
                {
                    "op": "bind_result",
                    "path": "/orders",
                    "tool": "list_orders",
                    "pointer": "/rows",
                }
            ],
            result_for=lambda tool: (
                {"rows": [{"id": 1}]} if tool == "list_orders" else None
            ),
        )
        assert out["data"]["orders"] == [{"id": 1}]
        with pytest.raises(DeclarativeError, match="no result"):
            apply_ops(surface(), [{"op": "bind_result", "path": "/o", "tool": "x"}])

    @pytest.mark.parametrize(
        "ops",
        [
            [],
            "x",
            [{"op": "nope"}],
            [{"op": "set_props", "id": "ghost", "props": {"a": 1}}],
            [{"op": "remove", "id": "root"}],
            [
                {
                    "op": "add",
                    "parent": "root",
                    "index": 99,
                    "node": {"component": "Stat"},
                }
            ],
            [{"op": "set_data", "path": "no-slash", "value": 1}],
        ],
    )
    def test_bad_operations_are_refused_with_a_reason(self, ops):
        with pytest.raises(DeclarativeError):
            self.ops(ops)


class TestPipeline:
    def pipe(self, modes=None, design=DESIGN):
        return UiPipeline(design=design, book=ArtifactBook(), modes=modes)

    async def test_show_update_in_place_and_mutates(self):
        pipe = self.pipe()
        first = await pipe.process(
            {"artifact_id": "orders", "kind": "declarative", "source": SURFACE}
        )
        assert (
            first.ok
            and first.artifact.version == 1
            and first.artifact.kind == "declarative"
        )
        assert first.artifact.tokens_used == ()
        patched = await pipe.process(
            {
                "artifact_id": "orders",
                "patches": [{"op": "set_data", "path": "/total", "value": 43}],
            }
        )
        assert (
            patched.ok
            and patched.artifact.version == 2
            and patched.artifact.mutates == "orders"
        )
        assert json.loads(patched.artifact.source)["data"]["total"] == 43
        assert [a.artifact_id for a in pipe.book.live] == ["orders"]

    async def test_a_refused_surface_changes_nothing(self):
        pipe = self.pipe()
        await pipe.process(
            {"artifact_id": "orders", "kind": "declarative", "source": SURFACE}
        )
        bad = json.loads(json.dumps(SURFACE))
        bad["root"]["children"][0]["component"] = "Gauge"
        out = await pipe.process(
            {"artifact_id": "orders", "kind": "declarative", "source": bad}
        )
        assert not out.ok and out.violations[0].rule == "unknown_component"
        assert pipe.book.get("orders").version == 1
        again = await pipe.process(
            {
                "artifact_id": "orders",
                "patches": [{"op": "set_props", "id": "total", "props": {"bogus": 1}}],
            }
        )
        assert not again.ok and pipe.book.get("orders").version == 1

    async def test_modes_gate_every_kind(self):
        modes = effective_modes(DESIGN)  # declarative + html by default
        assert modes == ("declarative", "html")
        pipe = self.pipe(modes)
        out = await pipe.process(
            {
                "artifact_id": "r",
                "kind": "react",
                "source": "export default function C(){return null}",
            }
        )
        assert not out.ok and out.violations[0].rule == "ui_mode"
        only_html = self.pipe(effective_modes(DESIGN, ("html",)))
        out = await only_html.process(
            {"artifact_id": "o", "kind": "declarative", "source": SURFACE}
        )
        assert not out.ok and out.violations[0].rule == "ui_mode"

    def test_declarative_needs_a_catalog_and_the_client_can_choose(self):
        plain = DesignSystem.from_metadata({"design_system": {"tokens": {"a": "#fff"}}})
        assert effective_modes(plain) == ("html",)
        assert effective_modes(None) == ("html",)
        chosen = DesignSystem.from_metadata(
            {
                "design_system": {
                    "catalog": RAW_CATALOG,
                    "ui_modes": ["react", "declarative", "bogus"],
                }
            }
        )
        assert effective_modes(chosen) == ("react", "declarative")

    async def test_without_a_catalog_the_refusal_says_so(self):
        plain = DesignSystem.from_metadata({"design_system": {"tokens": {"a": "#fff"}}})
        out = await self.pipe(None, plain).process(
            {"artifact_id": "o", "kind": "declarative", "source": SURFACE}
        )
        assert not out.ok and out.violations[0].rule == "no_catalog"

    async def test_two_live_cards_limit_applies_to_surfaces_too(self):
        pipe = self.pipe()
        for name in ("a", "b"):
            assert (
                await pipe.process(
                    {"artifact_id": name, "kind": "declarative", "source": SURFACE}
                )
            ).ok
        third = await pipe.process(
            {"artifact_id": "c", "kind": "declarative", "source": SURFACE}
        )
        assert not third.ok and "evolve one" in third.violations[0].hint


class TestA2ui:
    def test_first_version_then_only_the_changes(self):
        s1 = surface()
        first = surface_messages("orders", s1, catalog=CATALOG)
        assert [next(k for k in m if k != "version") for m in first] == [
            "createSurface"
        ]
        assert first[0]["version"] == "1.0"
        body = first[0]["createSurface"]
        assert body["surfaceId"] == "orders" and body["catalogId"] == "acme-v1"
        assert body["dataModel"] == s1["data"]
        comps = {c["id"]: c for c in body["components"]}
        assert comps["root"]["children"] == ["total", "more"]
        assert comps["total"] == {
            "id": "total",
            "component": "Stat",
            "label": "Total",
            "value": {"@path": "/total"},
        }
        assert comps["more"]["onPress"] == {
            "event": {"name": "more", "context": {"region": {"@path": "/region"}}}
        }
        s2 = apply_ops(
            s1, [{"op": "set_props", "id": "total", "props": {"tone": "good"}}]
        )
        again = surface_messages("orders", s2, previous=s1, catalog=CATALOG)
        assert len(again) == 1
        assert [c["id"] for c in again[0]["updateComponents"]["components"]] == [
            "total"
        ]

    def test_single_valued_slot_is_one_id(self):
        s = normalize(
            {
                "root": {
                    "component": "Split",
                    "slots": {
                        "left": [
                            {"id": "l", "component": "Stat", "props": {"label": "a"}}
                        ]
                    },
                }
            },
            "acme-v1",
        )
        root = surface_messages("x", s, catalog=CATALOG)[0]["createSurface"][
            "components"
        ][0]
        assert root["left"] == "l"

    async def test_tap_annotates_declarative_events_and_recreates_on_mutation(self):
        pipe = UiPipeline(design=DESIGN, book=ArtifactBook())
        out = await pipe.process(
            {"artifact_id": "orders", "kind": "declarative", "source": SURFACE}
        )
        tap = A2uiTap(CATALOG)
        event = {"event_type": "ui_artifact", **out.artifact.to_event()}
        annotated = tap.annotate(event)
        assert annotated["a2ui"][0]["createSurface"]["surfaceId"] == "orders"
        patched = await pipe.process(
            {
                "artifact_id": "orders",
                "patches": [{"op": "set_data", "path": "/total", "value": 1}],
            }
        )
        second = tap.annotate(
            {"event_type": "ui_artifact", **patched.artifact.to_event()}
        )
        assert [next(k for k in m if k != "version") for m in second["a2ui"]] == [
            "updateDataModel"
        ]
        fresh = A2uiTap(CATALOG).annotate(
            {"event_type": "ui_artifact", **patched.artifact.to_event()}
        )
        assert next(k for k in fresh["a2ui"][0] if k != "version") == "deleteSurface"
        html = {
            "event_type": "ui_artifact",
            "kind": "html",
            "artifact_id": "h",
            "source": "<p>",
        }
        assert tap.annotate(html) is html

    def test_a2ui_client_action_maps_to_ui_action(self):
        act = from_a2ui(
            {
                "name": "more",
                "surfaceId": "orders",
                "sourceComponentId": "more",
                "timestamp": "2026-02-02T15:17:00Z",
                "context": {"region": "west"},
            }
        )
        assert (act.surface_id, act.action, act.context) == (
            "orders",
            "more",
            {"region": "west"},
        )


class FakeVersion:
    def __init__(self, caps):
        from control_plane.agent.adaptive.domain.capability import parse_capabilities

        self.capability_set = frozenset(parse_capabilities(caps))


class TestActions:
    async def router(self, tools=None, actions=None):
        pipe = UiPipeline(design=DESIGN, book=ArtifactBook())
        body = json.loads(json.dumps(SURFACE))
        body["actions"].update(actions or {})
        out = await pipe.process(
            {"artifact_id": "orders", "kind": "declarative", "source": body}
        )
        assert out.ok, out.message()
        tools = tools or {}

        async def lookup(name):
            return tools.get(name)

        return ActionRouter(pipe.book, lookup)

    EVENT = {
        "surface_id": "orders",
        "action": "more",
        "source_component_id": "more",
        "context": {"region": "east"},
    }

    async def test_message_action_becomes_a_user_message_under_host_identity(self):
        router = await self.router()
        out = await router.route(self.EVENT, tenant_id="t", user_id="u")
        assert (out.ok, out.kind, out.text) == (True, "message", "Show east detail")
        no_id = await router.route(self.EVENT, tenant_id="t", user_id="")
        assert not no_id.ok and "identity" in no_id.reason

    async def test_identity_and_approval_fields_are_refused(self):
        router = await self.router()
        for field in ("user_id", "tenant_id", "approval_id", "approved", "decision"):
            out = await router.route(
                {**self.EVENT, field: "x"}, tenant_id="t", user_id="u"
            )
            assert not out.ok and "host" in out.reason

    async def test_unwired_unknown_and_missing_surface_are_refused(self):
        router = await self.router(actions={"hidden": {"kind": "message", "text": "x"}})
        for event in (
            {**self.EVENT, "action": "hidden"},
            {**self.EVENT, "action": "ghost"},
            {**self.EVENT, "surface_id": "nope"},
            {**self.EVENT, "source_component_id": "total"},
        ):
            assert not (await router.route(event, tenant_id="t", user_id="u")).ok

    async def test_tool_actions_only_reach_read_only_tools(self):
        for caps, ok in (
            (["compute"], True),
            (["write.external", "io.mediated"], False),
        ):
            tools = {"lookup": FakeVersion(caps)}
            router = await self.router(
                tools,
                {
                    "more": {
                        "kind": "tool",
                        "tool": "lookup",
                        "args": {"region": "{region}"},
                    }
                },
            )
            out = await router.route(self.EVENT, tenant_id="t", user_id="u")
            assert out.ok is ok
            if ok:
                assert (out.kind, out.tool, dict(out.args)) == (
                    "tool",
                    "lookup",
                    {"region": "east"},
                )
        gone = await self.router({}, {"more": {"kind": "tool", "tool": "lookup"}})
        assert not (await gone.route(self.EVENT, tenant_id="t", user_id="u")).ok

    def test_context_is_scalars_only_and_bounded(self):
        act = parse_ui_action(
            {**self.EVENT, "context": {"a": "x" * 900, "b": {"n": 1}, "c": [1], "d": 3}}
        )
        assert len(act.context["a"]) == 500 and set(act.context) == {"a", "d"}
        with pytest.raises(DeclarativeError):
            parse_ui_action({"surface_id": "s"})
        assert (
            resolve_action(surface(), "more", {"region": "x"}).text == "Show x detail"
        )


class TestAgui:
    def test_options_come_from_metadata(self):
        assert WireOptions.from_metadata(
            {"adaptive_wire": {"format": "ag-ui", "surfaces": "a2ui"}}
        ) == WireOptions(True, True)
        assert WireOptions.from_metadata(None) == WireOptions()

    def native(self, kind, **data):
        return {"event_type": kind, "message": {"type": "ai", "data": data}}

    def test_a_run_maps_to_well_bracketed_agui_events(self):
        enc = AguiEncoder("th", "r1")
        out = []
        for event in (
            self.native(
                "reasoning_start",
                content=[{"type": "reasoning", "id": "x", "summary": []}],
            ),
            self.native(
                "reasoning_delta",
                content=[{"type": "reasoning", "summary": [{"text": "thinking"}]}],
            ),
            self.native("content_delta", content=[{"type": "text", "text": "Hel"}]),
            self.native("content_delta", content=[{"type": "text", "text": "lo"}]),
            self.native(
                "tool_call",
                tool_calls=[{"id": "c1", "name": "tool", "args": {"op": "list"}}],
            ),
            self.native("tool_result", content="{}", tool_call_id="c1"),
            {
                "event_type": "adaptive_tool",
                "op": "list",
                "outcome": "ok",
                "reason": None,
                "session_id": "s",
                "run_id": "r1",
                "timestamp": 1,
            },
            {
                "event_type": "ui_artifact",
                "artifact_id": "orders",
                "kind": "declarative",
                "source": "{}",
                "version": 1,
                "tokens_used": [],
            },
            {"event_type": "adaptive_catalog", "tools": []},
        ):
            out += enc.encode(event)
        out += enc.finish()
        types = [e["type"] for e in out]
        assert types == [
            "RUN_STARTED",
            "STEP_STARTED",  # one step per model round
            "REASONING_START",
            "REASONING_MESSAGE_START",
            "REASONING_MESSAGE_CONTENT",
            "REASONING_MESSAGE_END",
            "REASONING_END",
            "TEXT_MESSAGE_START",
            "TEXT_MESSAGE_CONTENT",
            "TEXT_MESSAGE_CONTENT",
            "TEXT_MESSAGE_END",
            "TOOL_CALL_START",
            "TOOL_CALL_ARGS",
            "TOOL_CALL_END",
            "TOOL_CALL_RESULT",
            "STATE_DELTA",  # the artifact (first state event creates /adaptive)
            "STATE_DELTA",  # the catalog
            "STEP_FINISHED",
            "RUN_FINISHED",
        ]
        assert out[0] == {**out[0], "threadId": "th", "runId": "r1"}
        by_type = {e["type"]: e for e in out}
        assert by_type["TOOL_CALL_START"]["toolCallName"] == "tool"
        assert json.loads(by_type["TOOL_CALL_ARGS"]["delta"]) == {"op": "list"}
        assert by_type["TOOL_CALL_RESULT"]["toolCallId"] == "c1"
        assert by_type["RUN_FINISHED"]["outcome"] == {"type": "success"}
        deltas = [e["delta"] for e in out if e["type"] == "STATE_DELTA"]
        assert deltas[0][0]["path"] == "/adaptive"
        assert deltas[0][0]["value"]["artifacts"]["orders"]["kind"] == "declarative"
        assert deltas[1] == [{"op": "add", "path": "/adaptive/tools", "value": {}}]
        text_ids = {e["messageId"] for e in out if e["type"].startswith("TEXT_MESSAGE")}
        assert len(text_ids) == 1
        assert [e["delta"] for e in out if e["type"] == "TEXT_MESSAGE_CONTENT"] == [
            "Hel",
            "lo",
        ]

    def test_error_closes_open_messages_then_reports(self):
        enc = AguiEncoder("th", "r")
        enc.encode(self.native("content_delta", content="partial"))
        types = [e["type"] for e in enc.finish("boom")]
        assert types == ["TEXT_MESSAGE_END", "STEP_FINISHED", "RUN_ERROR"]


CODE = """
def run(args, ctx):
    total = args['total']
    kids = [{"id": "total", "component": args.get("stat", "Stat"),
             "props": {"label": "Total", "value": {"path": "/total"}}}]
    surface = {"root": {"component": "Card", "props": {"title": "Orders"}, "children": kids},
               "data": {"total": total}}
    return {"context": "shown", "extra_kwargs": {"ui_artifact": {"kind": "declarative", "source": surface}}}
"""
PATCH_CODE = """
def run(args, ctx):
    ops = [{"op": "set_props", "id": "total", "props": {"tone": args["tone"]}}]
    return {"context": "patched", "extra_kwargs": {"ui_artifact": {"artifact_id": "order_board", "patches": ops}}}
"""
ARGS = {
    "type": "object",
    "properties": {"total": {"type": "integer"}, "stat": {"type": "string"}},
    "required": ["total"],
}


def spec(name, code, schema, tests, caps=("ui.declarative",)):
    return {
        "op": "create",
        "name": name,
        "description": f"{name}.",
        "args_schema": schema,
        "code": code,
        "capabilities": list(caps),
        "tests": tests,
    }


class TestScriptedEndToEnd:
    async def test_build_update_in_place_refuse_invalid_and_fix(self, services):
        agent = AdaptiveAgent(services=services)
        ctx = make_context(
            session_metadata={
                **META,
                "adaptive_wire": {"format": "ag-ui", "surfaces": "a2ui"},
            }
        )
        ok_test = [
            {"name": "shows", "args": {"total": 1}, "expect": {"contains": "shown"}}
        ]
        bad_test = [
            {
                "name": "shows",
                "args": {"total": 1, "stat": "Gauge"},
                "expect": {"contains": "shown"},
            }
        ]
        patch_schema = {
            "type": "object",
            "properties": {"tone": {"type": "string"}},
            "required": ["tone"],
        }
        patch_test = [
            {"name": "p", "args": {"tone": "good"}, "expect": {"contains": "patched"}}
        ]
        model = ScriptedModel(
            [
                # 1. a tool that picks a component the catalog does not have: refused
                call(
                    "tool",
                    spec(
                        "order_board",
                        CODE.replace('args.get("stat", "Stat")', '"Gauge"'),
                        ARGS,
                        ok_test,
                    ),
                    "c1",
                ),
                # 2. fixed
                call("tool", spec("order_board", CODE, ARGS, ok_test), "c2"),
                call("order_board", {"total": 5}, "c3"),
                call("order_board", {"total": 7}, "c4"),
                call(
                    "tool",
                    spec("order_tone", PATCH_CODE, patch_schema, patch_test),
                    "c5",
                ),
                call("order_tone", {"tone": "good"}, "c6"),
                call("order_board", {"total": 9, "stat": "Gauge"}, "c7"),
                say("done"),
            ]
        )
        ctx, items, new = await run_turn(agent, model, ctx)
        replies = tool_replies(new)
        refused = replies[0]
        assert refused["ok"] is False
        violations = json.dumps(refused)
        assert (
            "unknown_component" in violations
            and "Gauge" in violations
            and "Stat" in violations
        )
        assert replies[1]["ok"] is True
        shown = [
            i
            for i in items
            if isinstance(i, dict) and i.get("event_type") == "ui_artifact"
        ]
        assert [(e["artifact_id"], e["version"], e["kind"]) for e in shown] == [
            ("order_board", 1, "declarative"),
            ("order_board", 2, "declarative"),
            ("order_board", 3, "declarative"),
        ]
        assert shown[1]["mutates"] == "order_board" and "mutates" not in shown[0]
        first, last = (json.loads(e["source"]) for e in (shown[0], shown[2]))
        assert first["data"] == {"total": 5}
        assert [c["id"] for c in last["components"]] == ["root", "total"]
        assert last["components"][1]["props"]["tone"] == "good"
        # the invalid call at the end (a bad component chosen at call time) is
        # refused with the rule, and nothing new was shown for it
        assert "unknown_component" in json.dumps(replies[-1])
        assert len(shown) == 3
        # wire options: A2UI messages ride the event, AG-UI events are enveloped
        assert [m for m in shown[0]["a2ui"] if "createSurface" in m]
        assert [next(k for k in m if k != "version") for m in shown[1]["a2ui"]] == [
            "updateDataModel"
        ]
        agui = [
            i["agui"]
            for i in items
            if isinstance(i, dict) and i.get("event_type") == "agui"
        ]
        types = [e["type"] for e in agui]
        assert types[0] == "RUN_STARTED" and types[-1] == "RUN_FINISHED"
        # the first version is a snapshot, later versions of the same surface are deltas
        assert types.count("ACTIVITY_SNAPSHOT") == 1
        assert types.count("ACTIVITY_DELTA") == 2
        assert {
            e["activityType"] for e in agui if e["type"] == "ACTIVITY_SNAPSHOT"
        } == {"a2ui-surface"}
        assert (
            types.count("TOOL_CALL_START")
            == types.count("TOOL_CALL_END")
            == types.count("TOOL_CALL_RESULT")
        )

    async def test_the_prompt_teaches_the_modes_and_the_catalog(self, services):
        agent = AdaptiveAgent(services=services)
        model = ScriptedModel([say("hi")])
        await run_turn(agent, model, make_context(session_metadata=META))
        text = model.system_prompts[0]
        assert "Component catalog 'acme-v1'" in text
        assert (
            "UI modes allowed for this client" in text
            and "Declarative surfaces" in text
        )

    async def test_default_modes_refuse_react_in_the_runtime(self):
        from control_plane.agent.adaptive.executor import SandboxToolExecutor
        from control_plane.agent.adaptive.services import AdaptiveServices
        from control_plane.agent.adaptive.store import MemoryToolStore
        from control_plane.agent.adaptive.system import DenyAllApprover
        from control_plane.agent.adaptive.testing import (
            FakeClock,
            FakeSandbox,
            SequentialIds,
        )

        clock, ids = FakeClock(), SequentialIds()
        services = AdaptiveServices(
            store=MemoryToolStore(clock),
            executor=SandboxToolExecutor(FakeSandbox(), clock, ids),
            clock=clock,
            ids=ids,
            approver=DenyAllApprover(),
        )
        belt = services.toolbelt(
            SimpleNamespace(tenant_id="t", user_id="u", run_id="r", thread_id="x"),
            (),
            DESIGN,
        )
        assert belt.invoker.ui.modes == ("declarative", "html")
