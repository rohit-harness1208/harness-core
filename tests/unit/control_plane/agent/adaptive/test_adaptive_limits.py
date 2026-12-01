"""What happens at the edges of a turn: a model that never stops calling tools,
tool results that are huge, calls that hang. The turn must end cleanly with a
message the user can read, not an exception that loses the whole answer."""

import dataclasses

import pytest
from conftest import add_spec  # noqa: E402
from test_adaptive_runtime import make_context, run_turn, tool_replies  # noqa: E402

from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent


@pytest.fixture
def agent(services):
    return AdaptiveAgent(services=services, max_rounds=4)


class TestRoundBudget:
    async def test_a_model_that_never_stops_calling_tools_is_ended_with_a_message(
        self, agent
    ):
        model = ScriptedModel(
            [call("tool", {"op": "list"}, f"c{i}") for i in range(50)]
        )
        ctx, items, new = await run_turn(agent, model)
        last = items[-1].messages[-1]
        assert last["type"] == "ai"
        text = last["data"]["content"]
        assert "step" in text.lower() or "round" in text.lower()
        assert model._n <= 6  # the budget, not the script, ended it

    async def test_the_next_turn_still_works_after_a_budget_stop(self, agent):
        runaway = ScriptedModel(
            [call("tool", {"op": "list"}, f"c{i}") for i in range(50)]
        )
        await run_turn(agent, runaway)
        model = ScriptedModel([say("fresh")])
        _, items, _ = await run_turn(agent, model, make_context(run_id="run-2"))
        assert items[-1].messages[-1]["data"]["content"] == "fresh"


class TestHugeResults:
    async def test_a_huge_tool_result_is_cut_for_the_model(self, agent, services):
        # the tool runs in a real subprocess: on a loaded machine the default 10 s
        # wall limit can fire (seen only in full runs beside other jobs), which is
        # not what this test is about
        services.limits = dataclasses.replace(services.limits, timeout_s=60)
        code = "def run(args, ctx):\n    return {'context': 'x' * 60000}\n"
        spec = add_spec(
            name="big_output",
            code=code,
            tests=[
                {"name": "t", "args": {"a": 1, "b": 1}, "expect": {"contains": "xxx"}}
            ],
        )
        model = ScriptedModel(
            [
                call("tool", spec, "c1"),
                call("big_output", {"a": 1, "b": 1}, "c2"),
                say("ok"),
            ]
        )
        _, _, new = await run_turn(agent, model)
        reply = tool_replies(new)[1]
        assert len(reply) < 21_000 and "omitted" in reply
