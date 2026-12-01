"""A UI tool the agent just created is bound in the very next round, whatever its
capabilities and whether or not the session has a design system; the create result
says how to call it; the call shows the card.

Regression for the 0/10 UI live run: its script sent only the ``tool`` meta-tool
to the model in every round, so the model rightly said the new tool "isn't
visible". The guard here is the real loop with a model that, like the Responses
API, can only call a tool it was bound to."""

import pytest
from conftest import add_spec, ui_tool_spec
from test_adaptive_runtime import DESIGN, make_context, run_turn, tool_replies

from control_plane.agent.adaptive.prompt import fragment
from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.agent.adaptive.ui.quality import QualityGate, RenderReport
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent

CARD = "<div>total 42</div>"


async def probe(_input):
    return RenderReport(True, text_chars=40, words=6)


class BoundOnlyModel(ScriptedModel):
    """Refuses (like the API) a call to a tool that is not in the bound list."""

    async def ainvoke(self, messages, config=None, **kwargs):
        reply = await super().ainvoke(messages, config, **kwargs)
        for pending in reply.tool_calls:
            assert pending["name"] in self.binds[-1], (
                f"the model called {pending['name']!r} but was bound to "
                f"{self.binds[-1]}"
            )
        return reply


@pytest.mark.parametrize("capabilities", [["ui.html"], ["ui.html", "ui.react"]])
@pytest.mark.parametrize("session", [DESIGN, {}], ids=["design", "no-design"])
async def test_a_created_ui_tool_is_bound_and_callable_in_the_next_round(
    services, capabilities, session
):
    services.quality = QualityGate(probe, widths=(360,))
    agent = AdaptiveAgent(services=services)
    model = BoundOnlyModel(
        [
            call("tool", ui_tool_spec(capabilities=capabilities), "c1"),
            call("show_card", {"id": "kpi", "source": CARD}, "c2"),
            say("done"),
        ]
    )
    _, items, new = await run_turn(agent, model, make_context(session_metadata=session))
    created = tool_replies(new)[0]
    assert created["ok"], created
    assert model.binds[0] == ["tool"] and model.binds[1] == ["tool", "show_card"]
    assert "call it by name (show_card)" in created["note"]
    assert "shows nothing" in created["note"]
    shown = [
        i for i in items if isinstance(i, dict) and i["event_type"] == "ui_artifact"
    ]
    assert [e["artifact_id"] for e in shown] == ["kpi"]


async def test_the_create_note_of_a_plain_tool_does_not_talk_about_ui(services):
    agent = AdaptiveAgent(services=services)
    model = BoundOnlyModel([call("tool", add_spec(), "c1"), say("ok")])
    _, _, new = await run_turn(agent, model, make_context())
    note = tool_replies(new)[0]["note"]
    assert "call it by name (add_numbers)" in note and "UI" not in note


def test_the_prompts_canonical_test_is_not_a_blank_placeholder():
    """The render gate refuses a nearly empty card, and the declared tests of a
    UI tool run through it: the example must not teach a card it would refuse."""
    assert "<p>hi</p>" not in fragment()
