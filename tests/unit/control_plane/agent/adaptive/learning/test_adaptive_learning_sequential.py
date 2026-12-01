"""Sequential gate (stop early when clear, extend while inconclusive) and the
counterfactual / live-claim checks that archive a stale skill whether or not the
agent obeyed it."""

from adaptive_learning_support import SCOPE, make_services, write_run

from control_plane.agent.adaptive.learning.config import LearningConfig
from control_plane.agent.adaptive.learning.domain.citations import (
    probes_of,
    verify_claims,
)
from control_plane.agent.adaptive.learning.domain.digest import digests
from control_plane.agent.adaptive.learning.domain.skill import SkillState
from control_plane.agent.adaptive.learning.ports import (
    BankTask,
    ReExecutor,
    TaskResult,
    TurnOutcome,
)
from control_plane.agent.adaptive.learning.testing import FixedBank, ScriptedLearner

BODY = (
    "## When this applies\nLooking up one account.\n\n"
    "## Procedure\nCall crm_search with the exact legal_name.\n\n"
    "## Pitfalls\nA nickname returns nothing.\n"
)
STEPS = [("c2", "crm_search", {"n": "Acme"}, '{"legal_name": "Acme", "id": 1}', True)]


def proposal():
    return {
        "skills": [
            {
                "name": "account-lookup",
                "description": "Find one account by legal name.",
                "when_to_use": "the request names an account",
                "tags": ["crm"],
                "body": BODY,
                "claims": [
                    {
                        "claim": "exact legal name",
                        "call_id": "c2",
                        "quote": '"legal_name": "Acme"',
                    }
                ],
            }
        ]
    }


def bank(n=18):
    return FixedBank([BankTask(f"t{i}", f"q{i}") for i in range(n)])


class Seen:
    def __init__(self, with_rounds, without=5, score=1.0):
        self.with_rounds, self.without, self.score = with_rounds, without, score
        self.tasks = set()

    async def __call__(self, task, library, epoch):
        self.tasks.add(task.id)
        if not task.id.startswith("t"):
            return TaskResult(1.0, 2, 100)
        i = int(task.id[1:])
        has = any(v.name == "account-lookup" for v in library)
        if has:
            r = self.with_rounds(i) if callable(self.with_rounds) else self.with_rounds
            return TaskResult(self.score, r, 800, ("account-lookup",))
        return TaskResult(1.0, self.without, 2000)


async def gate(clock, ids, sandbox, runner, **cfg):
    services = make_services(
        clock,
        ids,
        sandbox,
        model=ScriptedLearner(
            {
                "propose": proposal(),
                "lint": {"blocks": []},
                "outcome": {"accomplished": True},
            }
        ),
        runner=runner,
        banks=bank(),
        config=LearningConfig(gate_epochs=2, neighbour_tasks=6, **cfg),
    )
    await write_run(services.store, "r1", "find Acme", STEPS)
    report = await services.learning.learner.run_pass(SCOPE)
    entry = (await services.learning.skills.record(SCOPE, "account-lookup")).entries[0]
    return report, entry, services


def tasks_run(seen):
    return sorted(int(t[1:]) for t in seen.tasks if t.startswith("t"))


class TestSequentialGate:
    async def test_a_clear_gain_stops_after_the_first_stage(self, clock, ids, sandbox):
        seen = Seen(2)
        report, entry, _ = await gate(clock, ids, sandbox, seen)
        assert report.promoted == 1
        assert entry.gate["report"]["comparison"]["stages"] == 1
        assert tasks_run(seen) == list(range(6))  # nothing beyond the first stage

    async def test_clear_harm_stops_early_and_rejects(self, clock, ids, sandbox):
        seen = Seen(2, score=0.0)
        report, entry, _ = await gate(clock, ids, sandbox, seen)
        assert report.rejected == 1 or report.needs_review == 0
        assert entry.state is not SkillState.ACTIVE
        assert entry.gate["report"]["comparison"]["stages"] == 1
        assert tasks_run(seen) == list(range(6))

    async def test_no_effect_uses_the_whole_budget_and_is_not_promoted(
        self, clock, ids, sandbox
    ):
        seen = Seen(5)  # same rounds as without: never conclusive
        report, entry, _ = await gate(clock, ids, sandbox, seen)
        assert report.promoted == 0 and entry.state is not SkillState.ACTIVE
        assert entry.gate["report"]["comparison"]["stages"] == 3
        assert tasks_run(seen) == list(range(18))

    async def test_a_modest_gain_is_promoted_after_more_tasks(
        self, clock, ids, sandbox
    ):
        # 3 or 5 rounds against 5: -20% on average, inconclusive on 6 tasks
        seen = Seen(lambda i: 3 if i % 2 == 0 else 5)
        report, entry, _ = await gate(clock, ids, sandbox, seen)
        stages = entry.gate["report"]["comparison"]["stages"]
        assert report.promoted == 1 and stages in (2, 3)
        assert len(tasks_run(seen)) > 6  # it did extend

    async def test_a_single_stage_config_keeps_the_old_behaviour(
        self, clock, ids, sandbox
    ):
        seen = Seen(5)
        _, entry, _ = await gate(clock, ids, sandbox, seen, gate_stages=())
        assert entry.gate["report"]["comparison"]["stages"] == 1
        assert len(tasks_run(seen)) == 8  # gate_tasks


class FakeReexec(ReExecutor):
    def __init__(self, text):
        self.text = text

    async def rerun(self, tool, args):
        return self.text


async def active_skill(services, probes=()):
    skills = services.learning.skills
    v = await skills.propose(
        SCOPE,
        name="account-lookup",
        description="d",
        when_to_use="w",
        tags=[],
        body=BODY,
        probes=probes,
        by="learner",
    )
    await skills.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="admin-1")
    return v


def counterfactual(rounds, answer="Acme has id 1", with_rounds=3):
    async def run(prompt, library, epoch):
        shown = any(v.name == "account-lookup" for v in library)
        if shown:  # replay with the skill in context
            return TurnOutcome("Acme has id 1", rounds=with_rounds, tokens=100)
        return TurnOutcome(answer, rounds=rounds, tokens=100)

    return run


class TestCounterfactual:
    async def _runs(self, clock, ids, sandbox, cf, same=True):
        services = make_services(
            clock,
            ids,
            sandbox,
            model=ScriptedLearner(
                {
                    "propose": {"skills": []},
                    "outcome": {"accomplished": True, "support": [], "unsupported": []},
                    "same_answer": {"same": same},
                }
            ),
            counterfactual=cf,
            config=LearningConfig(min_rounds_to_learn=99),
        )
        v = await active_skill(services)
        for i in range(5):
            await write_run(
                services.store,
                f"r{i}",
                "find Acme",
                STEPS,
                answer="Acme has id 1",
                rounds=3,
                skills=[("account-lookup", v)],
            )
        report = await services.learning.learner.run_pass(SCOPE)
        record = await services.learning.skills.record(SCOPE, "account-lookup")
        return report, record.entries[0]

    async def test_an_ignored_skill_that_changes_nothing_is_archived(
        self, clock, ids, sandbox
    ):
        # the runs were fine, but without the skill: same answer, same rounds
        report, entry = await self._runs(clock, ids, sandbox, counterfactual(3))
        assert report.counterfactuals == 5 and report.no_better_without == 5
        assert entry.state is SkillState.ARCHIVED
        assert report.stale_archived == 1
        assert "no better than without" in entry.reason
        assert len(entry.outcomes.savings) == 5

    async def test_a_skill_that_saves_rounds_is_kept(self, clock, ids, sandbox):
        report, entry = await self._runs(clock, ids, sandbox, counterfactual(8))
        assert report.no_better_without == 0 and entry.state is SkillState.ACTIVE
        assert entry.outcomes.helpful == 5

    async def test_a_skill_that_changed_the_answer_is_kept(self, clock, ids, sandbox):
        report, entry = await self._runs(
            clock, ids, sandbox, counterfactual(3, answer="no idea"), same=False
        )
        assert entry.state is SkillState.ACTIVE

    async def test_without_a_counterfactual_runner_nothing_changes(
        self, clock, ids, sandbox
    ):
        report, entry = await self._runs(clock, ids, sandbox, None)
        assert report.counterfactuals == 0 and entry.state is SkillState.ACTIVE


class TestLiveClaims:
    async def _skill(self, clock, ids, sandbox, fresh):
        services = make_services(
            clock,
            ids,
            sandbox,
            model=ScriptedLearner({"propose": {"skills": []}}),
            reexecutor=FakeReexec(fresh),
        )
        await write_run(services.store, "r1", "find Acme", STEPS)
        runs = digests(await services.store.read_log(SCOPE))
        probes = probes_of(
            verify_claims(
                [{"claim": "c", "call_id": "c2", "quote": '"legal_name": "Acme"'}], runs
            )
        )
        assert probes[0]["verified"]
        await active_skill(services, probes)
        report = await services.learning.learner.verify_skills(SCOPE)
        record = await services.learning.skills.record(SCOPE, "account-lookup")
        return report, record.entries[0]

    async def test_a_skill_whose_cited_result_still_holds_is_kept(
        self, clock, ids, sandbox
    ):
        report, entry = await self._skill(
            clock, ids, sandbox, '{"legal_name": "Acme", "id": 1, "extra": 2}'
        )
        assert report.drift_archived == 0 and entry.state is SkillState.ACTIVE

    async def test_a_skill_whose_cited_result_drifted_is_archived(
        self, clock, ids, sandbox
    ):
        report, entry = await self._skill(
            clock, ids, sandbox, '{"name": "Acme", "id": 1}'
        )
        assert report.drift_archived == 1 and entry.state is SkillState.ARCHIVED
        assert "no longer hold" in entry.reason
