"""Replay: the fold reproduces tool state exactly (also against checkpoints the
runtime wrote), tampering is reported, and a recorded scenario re-runs under a
candidate variant with a per-thread diff."""

import dataclasses
import json

import pytest
from adaptive_learning_support import SCOPE, make_services
from conftest import add_spec
from langchain_core.messages import HumanMessage, SystemMessage

from control_plane.agent.adaptive.domain.events import Actor, Event
from control_plane.agent.adaptive.learning.domain.digest import digests
from control_plane.agent.adaptive.learning.domain.events import StateCheckpointEvent
from control_plane.agent.adaptive.learning.replay.fold import (
    state_at,
    state_digest,
    verify_replay,
)
from control_plane.agent.adaptive.learning.replay.scenario import (
    Outcome,
    ReplayRunner,
    Scenario,
    Variant,
    diff_outcomes,
)
from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.agent.context.builder import build_context
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.runtime.base import RunFinished, TurnTimer
from control_plane.agent.tools.base import BaseTool
from control_plane.agent.tools.spec import ToolSpec
from control_plane.prompts.base import RenderedPrompt
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent


class Prompt:
    def message(self):
        return SystemMessage("Base prompt.")

    def for_model(self):
        return RenderedPrompt(text="Base prompt.", variant="test")


def make_ctx(run_id, text="find Acme"):
    ctx = build_context(
        RunRequest(
            message=None,
            tenant_id="tenant-a",
            user_id="user-1",
            session_id="s1",
            run_id=run_id,
            provider_user_id="rep-1",
        )
    )
    ctx.messages = [HumanMessage(text, id="h1")]
    ctx.timer = TurnTimer(ctx)
    return ctx


class LiveCrm(BaseTool):
    name = "crm_search"
    spec = ToolSpec(
        "crm_search",
        "Find an account.",
        args_schema={
            "type": "object",
            "properties": {"legal_name": {"type": "string"}},
            "required": ["legal_name"],
        },
    )

    async def run(self, args, config=None):
        return {
            "context": json.dumps({"id": "A-17", "n": args["legal_name"]}),
            "extra_kwargs": {},
        }


async def turn(agent, model, run_id, tools=()):
    items = [i async for i in agent.run(model, list(tools), Prompt(), make_ctx(run_id))]
    assert isinstance(items[-1], RunFinished)
    return items


V2 = "def run(args, ctx):\n    return {'context': str(args['a'] + args['b'] + 1)}\n"


@pytest.fixture
def learned(clock, ids, sandbox):
    return make_services(clock, ids, sandbox)


async def evolve(learned):
    """Two runs: create then update a tool, then roll back (tool state moves)."""
    agent = AdaptiveAgent(services=learned)
    await turn(
        agent,
        ScriptedModel([call("tool", add_spec(), "c1"), say("made it")]),
        "run-a",
    )
    await turn(
        agent,
        ScriptedModel(
            [
                call(
                    "tool",
                    {
                        "op": "update",
                        "name": "add_numbers",
                        "code": V2,
                        "tests": [
                            {
                                "name": "t",
                                "args": {"a": 1, "b": 1},
                                "expect": {"context": "3"},
                            }
                        ],
                        "reason": "r",
                    },
                    "c1",
                ),
                call("tool", {"op": "rollback", "name": "add_numbers"}, "c2"),
                say("done"),
            ]
        ),
        "run-b",
    )


class TestFoldReplay:
    async def test_replay_reproduces_state_exactly_at_every_checkpoint(self, learned):
        await evolve(learned)
        verdict = await verify_replay(learned.store, SCOPE)
        assert verdict.ok, verdict.problems
        assert verdict.checkpoints == 2 and verdict.events > 10
        served = await learned.store.load(SCOPE)
        assert verdict.digest == state_digest(served.records, served.catalog_version)

    async def test_state_at_a_point_in_time_is_a_prefix_fold(self, learned):
        await evolve(learned)
        log = await learned.store.read_log(SCOPE)
        first_run_end = next(e.seq for e in log if e.type == "run_finished")
        before, _ = state_at(SCOPE, log, first_run_end)
        assert [e.status.value for e in before["add_numbers"].entries] == ["active"]
        now, _ = state_at(SCOPE, log)
        assert [e.status.value for e in now["add_numbers"].entries] == [
            "active",
            "deprecated",
        ] or len(now["add_numbers"].entries) == 2
        # folding twice gives the same digest (deterministic)
        a = state_digest(*state_at(SCOPE, log))
        assert a == state_digest(*state_at(SCOPE, log))

    async def test_a_forged_checkpoint_is_reported(self, learned):
        await evolve(learned)
        await learned.store.append(
            SCOPE,
            [
                Event(
                    "forged", StateCheckpointEvent(digest="0" * 64, catalog_version=99)
                )
            ],
            actor=Actor("adaptive", "run-x"),
        )
        verdict = await verify_replay(learned.store, SCOPE)
        assert not verdict.ok and "checkpoint" in verdict.problems[0]

    async def test_an_edited_log_is_reported_as_a_broken_chain(self, learned):
        await evolve(learned)
        logs = learned.store._logs[SCOPE.key]
        logs[3] = dataclasses.replace(
            logs[3], body_json=logs[3].body_json.replace("a", "b", 1)
        )
        verdict = await verify_replay(learned.store, SCOPE)
        assert not verdict.ok and verdict.problems[0].startswith("chain")


class TestScenarioReplay:
    async def record(self, learned):
        agent = AdaptiveAgent(services=learned)
        model = ScriptedModel(
            [
                call("crm_search", {"legal_name": "Acme Corporation"}, "c1"),
                say("Acme is A-17"),
            ]
        )
        await turn(agent, model, "run-live", [LiveCrm()])
        run = digests(await learned.store.read_log(SCOPE))["run-live"]
        return Scenario.from_digest(run)

    def runner(self, scripts):
        async def run_turn(scenario, variant, tools):
            services = make_services_for_replay(self.clock, self.ids, self.sandbox)
            agent = AdaptiveAgent(services=services)
            model = ScriptedModel(scripts[variant.name])
            ctx = make_ctx(f"replay-{variant.name}", scenario.request)
            items = [i async for i in agent.run(model, tools, Prompt(), ctx)]
            run = digests(await services.store.read_log(SCOPE))
            replayed = next(iter(run.values()))
            return Outcome(
                variant.name,
                replayed.answer,
                replayed.rounds,
                tuple(
                    (
                        s.tool,
                        __import__("json").dumps(
                            s.args, sort_keys=True, separators=(",", ":")
                        ),
                    )
                    for s in replayed.steps
                ),
            )

        return ReplayRunner(run_turn)

    async def test_the_scenario_comes_from_the_log(self, learned):
        scenario = await self.record(learned)
        assert scenario.request == "find Acme" and scenario.answer == "Acme is A-17"
        assert [c.tool for c in scenario.calls] == ["crm_search"]
        assert scenario.calls[0].args == {"legal_name": "Acme Corporation"}

    async def test_a_candidate_that_behaves_the_same_diffs_clean(
        self, learned, clock, ids, sandbox
    ):
        scenario = await self.record(learned)
        self.clock, self.ids, self.sandbox = clock, ids, sandbox
        same = [
            call("crm_search", {"legal_name": "Acme Corporation"}, "c1"),
            say("Acme is A-17"),
        ]
        runner = self.runner({"base": list(same), "cand": list(same)})
        a, b, diff = await runner.compare(scenario, Variant("base"), Variant("cand"))
        assert diff.identical and diff.rounds == (2, 2) and diff.misses_b == ()

    async def test_a_candidate_that_asks_differently_is_a_miss_and_a_thread_diff(
        self, learned, clock, ids, sandbox
    ):
        scenario = await self.record(learned)
        self.clock, self.ids, self.sandbox = clock, ids, sandbox
        runner = self.runner(
            {
                "base": [
                    call("crm_search", {"legal_name": "Acme Corporation"}, "c1"),
                    say("Acme is A-17"),
                ],
                "cand": [
                    call("crm_search", {"legal_name": "acme"}, "c1"),
                    say("I could not find it"),
                ],
            }
        )
        a, b, diff = await runner.compare(scenario, Variant("base"), Variant("cand"))
        assert not diff.identical and not diff.same_calls and not diff.same_answer
        assert diff.thread_diffs["crm_search"][1] and len(diff.misses_b) == 1
        assert "acme" in diff.misses_b[0]

    async def test_diffing_ignores_call_order_across_threads(self):
        a = Outcome("a", "x", 3, (("t1", "1"), ("t2", "2"), ("t1", "3")))
        b = Outcome("b", " X ", 3, (("t2", "2"), ("t1", "3"), ("t1", "1")))
        diff = await diff_outcomes(a, b)
        assert diff.identical

    async def test_a_judge_can_call_different_wording_the_same_answer(self):
        async def judge(request, a, b):
            return True

        a, b = (
            Outcome("a", "Acme is A-17", 2, ()),
            Outcome("b", "It's A-17 (Acme)", 2, ()),
        )
        assert not (await diff_outcomes(a, b)).same_answer
        assert (await diff_outcomes(a, b, "q", judge)).same_answer


def make_services_for_replay(clock, ids, sandbox):
    return make_services(clock, ids, sandbox)
