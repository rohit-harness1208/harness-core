"""The catalog in a turn: the block reaches the model's prompt before its first round, and a finished
turn is recorded for the history signal."""

from test_adaptive_runtime import AdaptiveAgent, make_context, run_turn

from control_plane.agent.adaptive.testing import ScriptedModel, say


class FakeHub:
    def __init__(self):
        self.recorded = []

    async def prefetch(self, context, request):
        return "# Data you can reach\nsrc.task [table]"

    async def record(self, context, request, messages):
        self.recorded.append((request, messages))


async def test_the_block_reaches_the_prompt_before_the_first_round_and_the_turn_is_recorded(
    services,
):
    hub = FakeHub()
    services.catalog = hub
    model = ScriptedModel([say("done")])
    await run_turn(AdaptiveAgent(services=services), model, make_context())
    assert "src.task [table]" in model.system_prompts[0]
    assert len(hub.recorded) == 1 and hub.recorded[0][0] == "do it"
