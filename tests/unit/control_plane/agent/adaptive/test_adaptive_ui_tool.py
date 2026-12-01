"""No built-in UI: the agent creates its own UI tool, shows a card, mutates it by
patch, meets the two-card limit, and a refused update keeps the live version.
Scripted model, no network. The only harness surface is the ``tool`` meta-tool."""

import pytest
from conftest import ui_tool_spec
from test_adaptive_runtime import DESIGN, make_context, run_turn, tool_replies

from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.agent.adaptive.ui.quality import QualityGate, RenderReport
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent

CARD = '<div style="color: var(--color-fg)">total 42</div>'


async def probe(_input):
    return RenderReport(True, text_chars=40, words=6)


@pytest.fixture
def agent(services):
    services.quality = QualityGate(probe, widths=(360,))
    return AdaptiveAgent(services=services)


def events(items, kind):
    return [i for i in items if isinstance(i, dict) and i.get("event_type") == kind]


async def turn(agent, script):
    ctx = make_context(session_metadata=DESIGN)
    _, items, new = await run_turn(agent, ScriptedModel(script), ctx)
    return items, tool_replies(new)


class TestTheAgentBuildsItsOwnUi:
    async def test_it_creates_a_ui_tool_shows_a_card_and_patches_it(self, agent):
        items, replies = await turn(
            agent,
            [
                call("tool", ui_tool_spec(), "c1"),
                call("show_card", {"id": "kpi", "source": CARD}, "c2"),
                call(
                    "show_card",
                    {"id": "kpi", "patches": [{"find": "42", "replace": "43"}]},
                    "c3",
                ),
                say("done"),
            ],
        )
        assert replies[0]["ok"] and replies[0]["tool"]["status"] == "active"
        assert "card kpi v1 shown; live cards: kpi v1" in replies[1]
        assert "card kpi v2 shown; live cards: kpi v2" in replies[2]
        shown = events(items, "ui_artifact")
        assert [(e["artifact_id"], e["version"]) for e in shown] == [
            ("kpi", 1),
            ("kpi", 2),
        ]
        assert shown[1]["mutates"] == "kpi" and "total 43" in shown[1]["source"]

    async def test_the_third_card_hits_the_limit_and_the_error_says_how_to_evolve(
        self, agent
    ):
        _, replies = await turn(
            agent,
            [
                call("tool", ui_tool_spec(), "c1"),
                call("show_card", {"id": "a", "source": CARD}, "c2"),
                call("show_card", {"id": "b", "source": CARD}, "c3"),
                call("show_card", {"id": "c", "source": CARD}, "c4"),
                say("done"),
            ],
        )
        assert "live cards: a v1, b v1" in replies[2]
        text = str(replies[3])
        assert "at most 2" in text and "evolve one" in text

    async def test_a_refused_update_keeps_the_live_version(self, agent, services):
        ctx = make_context(session_metadata=DESIGN)
        script = [
            call("tool", ui_tool_spec(), "c1"),
            call("show_card", {"id": "kpi", "source": CARD}, "c2"),
            call(
                "show_card",
                {
                    "id": "kpi",
                    "patches": [{"find": "42", "replace": "<script>1</script>"}],
                },
                "c3",
            ),
            call(
                "show_card",
                {"id": "kpi", "patches": [{"find": "nowhere", "replace": "x"}]},
                "c4",
            ),
            say("done"),
        ]
        _, items, new = await run_turn(agent, ScriptedModel(script), ctx)
        replies = tool_replies(new)
        assert "html_script" in str(replies[2]) and "nothing was shown" in str(
            replies[2]
        )
        assert "0 times" in str(replies[3])
        live = services.book_for(ctx).live
        assert [(a.artifact_id, a.version) for a in live] == [("kpi", 1)]
        assert "total 42" in live[0].source
        assert [e["version"] for e in events(items, "ui_artifact")] == [1]

    async def test_close_is_an_output_not_an_operation(self, agent, services):
        ctx = make_context(session_metadata=DESIGN)
        script = [
            call("tool", ui_tool_spec(), "c1"),
            call("show_card", {"id": "kpi", "source": CARD}, "c2"),
            call("show_card", {"id": "kpi", "close": True}, "c3"),
            say("done"),
        ]
        _, items, new = await run_turn(agent, ScriptedModel(script), ctx)
        assert "card kpi closed; live cards: none" in tool_replies(new)[2]
        assert services.book_for(ctx).live == ()
        closed = events(items, "ui_artifact_closed")
        assert [e["artifact_id"] for e in closed] == ["kpi"]

    async def test_the_quality_gate_still_judges_a_tool_card(self, services):
        async def bad(_input):
            return RenderReport(True, text_chars=40, words=6, overflow_x=True)

        services.quality = QualityGate(bad, widths=(360,))
        agent = AdaptiveAgent(services=services)
        _, replies = await turn(agent, [call("tool", ui_tool_spec(), "c1"), say("x")])
        assert replies[0]["ok"] is False and "render_overflow" in str(replies[0])

    async def test_a_ui_tool_needs_the_capability(self, agent):
        _, replies = await turn(
            agent,
            [call("tool", ui_tool_spec(capabilities=[]), "c1"), say("x")],
        )
        assert replies[0]["ok"] is False


class TestNoBuiltinSurfaceBeyondTheToolMetaTool:
    async def test_the_artifact_op_does_not_exist(self, agent):
        _, replies = await turn(
            agent,
            [
                call(
                    "tool",
                    {
                        "op": "artifact",
                        "artifact_id": "x",
                        "kind": "html",
                        "source": CARD,
                    },
                    "c1",
                ),
                say("x"),
            ],
        )
        assert (
            replies[0]["ok"] is False and "unknown op" in replies[0]["error"]["message"]
        )

    async def test_a_fresh_agent_has_only_the_tool_meta_tool(self, agent, services):
        ctx = make_context(session_metadata=DESIGN)
        belt = services.toolbelt(ctx, (), None)
        names = [t.name for t in (await belt.snapshot()).tools]
        assert names == ["tool"]
