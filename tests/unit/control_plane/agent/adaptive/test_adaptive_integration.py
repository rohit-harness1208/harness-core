"""All the adaptive pieces together, driven by a scripted model (no network):
an agent creates a tool, shows an html artifact, shows a react artifact and
evolves it in place, authors an external ``io.mediated`` tool that parks pending
approval, and after two people approve that exact hash it runs through the
broker. Run on the memory store and on the database store (SQLite)."""

import json

import pytest
from adaptive_trust_world import build_world
from conftest import add_spec, ui_tool_spec
from store_support import StoreKit
from test_adaptive_runtime import (
    DESIGN,
    agent_scope,
    make_context,
    run_turn,
    tool_replies,
)

from control_plane.agent.adaptive.testing import FakeClock, ScriptedModel, call, say
from control_plane.agent.adaptive.ui.quality import QualityGate, RenderReport
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent

REACT = (
    "import { Card } from '@design-system';\n"
    "export default function C() {\n"
    '  return <Card title="Dose">total 42</Card>;\n'
    "}\n"
)
HTML = '<div style="color: var(--color-fg)">hello</div>'


async def probe(_input):
    return RenderReport(True, text_chars=40, words=6)


@pytest.fixture(params=["memory", "db_sqlite"])
async def tw(request, tmp_path):
    kit = StoreKit(request.param, tmp_path)
    clock = FakeClock()
    world = await build_world(store=kit.build(clock), clock=clock)
    world.services.quality = QualityGate(probe, widths=(360,))
    yield world
    await world.stop()
    kit.dispose()


async def test_everything_composes(tw):
    agent = AdaptiveAgent(services=tw.services)
    ctx = make_context(session_metadata=DESIGN)
    spec = tw.create_order_spec()
    model = ScriptedModel(
        [
            call("tool", add_spec(), "c1"),
            call("add_numbers", {"a": 2, "b": 3}, "c2"),
            call("tool", ui_tool_spec(), "c2b"),
            call("show_card", {"id": "note", "source": HTML}, "c3"),
            call("show_card", {"id": "dose", "kind": "react", "source": REACT}, "c4"),
            call(
                "show_card",
                {"id": "dose", "patches": [{"find": "42", "replace": "9"}]},
                "c5",
            ),
            call("tool", spec, "c6"),
            say("waiting for approval"),
        ]
    )
    ctx, items, new = await run_turn(agent, model, ctx)
    replies = tool_replies(new)
    assert replies[0]["ok"] and replies[1] == "5" and replies[2]["ok"]
    assert "card note v1 shown" in replies[3]
    assert "card dose v1 shown" in replies[4]
    assert "card dose v2 shown; live cards: note v1, dose v2" in replies[5]
    shown = [
        i for i in items if isinstance(i, dict) and i.get("event_type") == "ui_artifact"
    ]
    assert "total 9" in shown[2]["source"]
    assert [(e["artifact_id"], e["version"]) for e in shown] == [
        ("note", 1),
        ("dose", 1),
        ("dose", 2),
    ]
    assert shown[2]["mutates"] == "dose"
    parked = replies[6]
    assert parked["ok"] and parked["tool"]["status"] == "pending_approval"
    assert tw.world.orders == []  # nothing ran

    # a person approves exactly this version (two people for a write)
    await tw.approve(parked["approval"]["id"], "alice", "bob")
    record = (await tw.store.load(agent_scope(ctx))).records["create_order"]
    assert record.active is not None

    # the next turn: the tool is callable, and the artifacts are still live
    model = ScriptedModel(
        [
            call("create_order", {"client_ref": "r1", "item": "bolt", "qty": 2}, "d1"),
            call("show_card", {"id": "dose", "close": True}, "d2"),
            say("done"),
        ]
    )
    ctx2 = make_context(session_metadata=DESIGN, thread_id=ctx.thread_id)
    _, _, new2 = await run_turn(agent, model, ctx2)
    replies = tool_replies(new2)
    assert "order placed" in replies[0]
    assert [o["client_ref"] for o in tw.world.orders] == ["r1"]
    # the cards are still live across turns
    assert "card dose closed; live cards: note v1" in replies[1]
    assert "tok-orders" not in json.dumps(replies)
