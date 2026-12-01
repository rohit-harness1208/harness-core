"""Contract v0 (``adaptive/CONTRACT.md``): the adaptive stream events and the
inbound design system, through the real runtime with a scripted model."""

import pytest
from conftest import add_spec
from test_adaptive_runtime import (
    CARD_CODE,
    CARD_SCHEMA,
    DESIGN,
    Prompt,
    make_context,
)

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.prompt import AdaptivePrompt
from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.agent.adaptive.wire import (
    WireEmitter,
    approval_request_event,
    tokens_used,
)
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent

CARD = add_spec(
    name="show_card",
    description="Show a titled card.",
    args_schema=CARD_SCHEMA,
    code=CARD_CODE,
    capabilities=["ui.html"],
    tests=[
        {
            "name": "renders",
            "args": {"title": "Hi"},
            "expect": {"contains": "card shown"},
        }
    ],
)


async def events_of(services, script, **ctx):
    agent = AdaptiveAgent(services=services)
    context = make_context(**ctx)
    items = [
        i
        async for i in agent.run(ScriptedModel(script), [], Prompt(), context)
        if isinstance(i, dict)
    ]
    return [i for i in items if i["event_type"].startswith(("adaptive_", "ui_"))], items


async def test_adaptive_tool_events_for_every_op(services):
    adaptive, items = await events_of(
        services,
        [
            call("tool", {"op": "list"}, "c1"),
            call("tool", add_spec(), "c2"),
            call("tool", add_spec(), "c3"),
            call("tool", {"op": "read", "name": "add_numbers"}, "c4"),
            call("tool", {"op": "delete", "name": "add_numbers"}, "c5"),
            say("ok"),
        ],
    )
    tools = [e for e in adaptive if e["event_type"] == "adaptive_tool"]
    assert [(e["op"], e["outcome"]) for e in tools] == [
        ("list", "ok"),
        ("create", "ok"),
        ("create", "rejected"),
        ("read", "ok"),
        ("delete", "ok"),
    ]
    assert tools[0]["tool"] is None and tools[0]["reason"] is None
    assert tools[1]["tool"] == {
        "name": "add_numbers",
        "version": 1,
        "status": "active",
        "description": "Add two integers.",
        "capabilities": ["compute"],
    }
    assert tools[2]["reason"].startswith("already_exists")
    assert tools[4]["tool"]["status"] == "deleted"
    assert all(e["session_id"] == "s1" and e["run_id"] == "run-1" for e in tools)
    order = [i["event_type"] for i in items]
    assert order.index("adaptive_tool") > order.index("tool_result")


async def test_a_gate_rejection_is_reported_with_its_stage(services):
    broken = add_spec(code="import os\n" + add_spec()["code"])
    adaptive, _ = await events_of(services, [call("tool", broken, "c1"), say("ok")])
    event = adaptive[0]
    assert event["outcome"] == "rejected" and event["reason"] == "gate_rejected: static"
    assert event["tool"]["status"] == "rejected" and event["tool"]["version"] == 1


async def test_catalog_is_last_and_lists_created_tools(services):
    adaptive, items = await events_of(
        services, [call("tool", add_spec(), "c1"), say("ok")]
    )
    catalog = adaptive[-1]
    assert catalog["event_type"] == "adaptive_catalog"
    assert catalog["tools"] == [
        {
            "name": "add_numbers",
            "description": "Add two integers.",
            "version": 1,
            "status": "active",
        }
    ]


async def test_catalog_is_empty_when_nothing_was_created(services):
    adaptive, _ = await events_of(services, [say("hi")])
    assert adaptive[-1]["tools"] == []


async def test_ui_artifact_and_mutation(services):
    update_code = CARD_CODE.replace("color: var(--color-fg)", "margin: var(--space-2)")
    adaptive, _ = await events_of(
        services,
        [
            call("tool", CARD, "c1"),
            call("show_card", {"title": "One"}, "c2"),
            call("show_card", {"title": "Two"}, "c3"),
            call(
                "tool",
                {
                    "op": "update",
                    "name": "show_card",
                    "code": update_code,
                    "tests": CARD["tests"],
                },
                "c4",
            ),
            call("show_card", {"title": "Three"}, "c5"),
            say("ok"),
        ],
        session_metadata=DESIGN,
    )
    cards = [e for e in adaptive if e["event_type"] == "ui_artifact"]
    assert [(c["artifact_id"], c["version"], c["mutates"]) for c in cards] == [
        ("show_card", 1, False),
        ("show_card", 1, True),
        ("show_card", 2, True),
    ]
    assert cards[0]["kind"] == "html" and "One" in cards[0]["source"]
    assert cards[0]["tokens_used"] == ["color-fg"]
    assert cards[2]["tokens_used"] == ["space-2"]


async def test_a_rejected_first_attempt_is_not_a_mutation(services):
    bad = dict(CARD, code=CARD_CODE.replace("var(--color-fg)", "#ff00ff"))
    adaptive, _ = await events_of(
        services,
        [
            call("tool", bad, "c1"),
            call("tool", CARD, "c2"),
            call("show_card", {"title": "One"}, "c3"),
            say("ok"),
        ],
        session_metadata=DESIGN,
    )
    card = next(e for e in adaptive if e["event_type"] == "ui_artifact")
    assert (card["version"], card["mutates"]) == (2, False)


def test_tokens_used_limits_to_the_design_system():
    design = DesignSystem((("a", "1"),))
    assert tokens_used("var(--a) var(--zzz)", design) == ["a"]
    assert tokens_used("var(--b) var(--a)") == ["a", "b"]


def test_emitter_ignores_other_events():
    emitter = WireEmitter("s", "r")
    assert emitter.after({"event_type": "content_delta"}) == []
    assert emitter.after({"event_type": "tool_result", "message": {}}) == []


def test_approval_request_shape_is_fixed():
    event = approval_request_event(
        approval_id="a1",
        tool={"name": "t", "version": 1, "hash": "h"},
        capabilities=["io.mediated"],
        summary="s",
        expires_at=1,
        session_id="s",
        run_id="r",
    )
    assert event["event_type"] == "adaptive_approval_request"
    assert set(event) >= {
        "approval_id",
        "tool",
        "capabilities",
        "summary",
        "expires_at",
    }


class TestInboundDesignSystem:
    FULL = {
        "design_system": {
            "name": "acme",
            "tokens": {"--text": "#111", "surface": "#fff"},
            "components": [
                {"name": "Card", "props": ["title", "tone"]},
                "Stat",
                {"props": ["x"]},
                7,
            ],
            "rules": ["Cards have a title row", "", 3],
        }
    }

    def test_parses_the_contract_shape(self):
        design = DesignSystem.from_metadata(self.FULL)
        assert design.name == "acme" and design.token_names == {"text", "surface"}
        assert design.components == ("Card", "Stat", "7")
        assert dict(design.component_props)["Card"] == ("title", "tone")
        assert design.rules == ("Cards have a title row", "3")

    def test_describe_names_everything(self):
        text = DesignSystem.from_metadata(self.FULL).describe()
        assert "(acme)" in text and "var(--text) = #111" in text
        assert "Card(title, tone)" in text and "Stat" in text
        assert "- Cards have a title row" in text

    @pytest.mark.parametrize(
        "bad", [{"design_system": {"components": 5, "rules": "x", "name": 1}}]
    )
    def test_malformed_parts_degrade(self, bad):
        design = DesignSystem.from_metadata(bad)
        assert design.empty and design.components == () and design.rules == ()

    def test_reaches_context_and_prompt(self):
        context = make_context(session_metadata=self.FULL)
        assert context.session_metadata["design_system"]["name"] == "acme"
        design = DesignSystem.from_metadata(context.session_metadata)
        text = AdaptivePrompt(Prompt(), design).message().content
        assert "Base prompt." in text and "var(--text)" in text and "Cards have" in text
