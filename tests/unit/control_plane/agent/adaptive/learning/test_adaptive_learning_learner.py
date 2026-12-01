"""The learner: run digests, verbatim citations, proposals, the promotion gate
(evidence classes, held-out comparison, harm, coexistence), the job (idempotent,
cost-bounded, outcome counters, archive) and the registry wiring."""

from adaptive_learning_support import SCOPE, make_services, write_run

from control_plane.agent.adaptive.domain.events import Actor
from control_plane.agent.adaptive.learning.config import LearningConfig
from control_plane.agent.adaptive.learning.domain.citations import verify_claims
from control_plane.agent.adaptive.learning.domain.digest import (
    digests,
    render_digest,
    turn_summary,
)
from control_plane.agent.adaptive.learning.domain.promotion import (
    Thresholds,
    check_approver,
    compare,
    decide,
    decide_class_b,
    evidence_class_of,
)
from control_plane.agent.adaptive.learning.domain.skill import SkillState
from control_plane.agent.adaptive.learning.domain.stats import (
    bootstrap_ci,
    fisher_one_sided,
    wilson,
)
from control_plane.agent.adaptive.learning.ports import BankTask, TaskResult
from control_plane.agent.adaptive.learning.testing import (
    FixedBank,
    ScriptedLearner,
    fake_runner,
)

STEPS = [
    ("c1", "crm_list", {"limit": 50}, "rows: 50 accounts, no filter support", True),
    (
        "c2",
        "crm_search",
        {"legal_name": "Acme Corporation"},
        '{"id": "A-17", "legal_name": "Acme Corporation", "tier": "gold"}',
        True,
    ),
]
GOOD_BODY = (
    "## When this applies\nLooking up one account.\n\n"
    "## Procedure\nCall crm_search with the exact legal_name, not crm_list.\n\n"
    "## Pitfalls\nA nickname returns nothing.\n"
)


def proposal(**kw):
    skill = {
        "name": "account-lookup",
        "description": "Find one account by its legal name.",
        "when_to_use": "the request names an account",
        "tags": ["crm"],
        "body": GOOD_BODY,
        "claims": [
            {
                "claim": "search takes the exact legal name",
                "call_id": "c2",
                "quote": '"legal_name": "Acme Corporation"',
            }
        ],
    }
    skill.update(kw)
    return {"skills": [skill]}


def tasks(n=8):
    return [
        BankTask(f"t{i}", f"look up account {i}", skill="account-lookup")
        for i in range(n)
    ]


def good_runner():
    return fake_runner(
        lambda t, e: TaskResult(1.0, rounds=2, tokens=800, loaded=("account-lookup",)),
        lambda t, e: TaskResult(1.0, rounds=5, tokens=2000),
    )


def candidate_named_runner(with_skill, without):
    async def run(task, library, epoch):
        has = any(v.name == "account-lookup" for v in library)
        return with_skill(task, epoch) if has else without(task, epoch)

    return run


def build(clock, ids, sandbox, script, *, runner=None, banks=None, config=None):
    model = ScriptedLearner(script)
    services = make_services(
        clock,
        ids,
        sandbox,
        model=model,
        runner=runner,
        banks=banks,
        config=config or LearningConfig(),
    )
    return services, model


class TestDomain:
    async def test_digest_folds_a_run_from_the_log(self, clock, ids, sandbox):
        services, _ = build(clock, ids, sandbox, {})
        store = services.store
        await write_run(store, "r1", "find Acme", STEPS, rounds=3)
        run = digests(await store.read_log(SCOPE))["r1"]
        assert run.finished and run.request == "find Acme" and run.rounds == 3
        assert [s.tool for s in run.steps] == ["crm_list", "crm_search"]
        assert run.steps[1].args == {"legal_name": "Acme Corporation"}
        assert "crm_search" in render_digest(run)

    def test_turn_summary_reads_stored_messages(self):
        messages = [
            {"type": "human", "data": {"content": "old"}},
            {"type": "ai", "data": {"content": "old answer"}},
            {"type": "human", "data": {"content": [{"type": "text", "text": "new"}]}},
            {"type": "ai", "data": {"content": "", "tool_calls": [{"id": "x"}]}},
            {"type": "tool", "data": {"content": "r"}},
            {"type": "ai", "data": {"content": [{"type": "text", "text": "final"}]}},
        ]
        assert turn_summary(messages) == ("new", "final", 2)

    async def test_citations_are_checked_verbatim_in_code(self, clock, ids, sandbox):
        services, _ = build(clock, ids, sandbox, {})
        await write_run(services.store, "r1", "q", STEPS)
        runs = digests(await services.store.read_log(SCOPE))
        good = {
            "claim": "a",
            "call_id": "c2",
            "quote": '"legal_name":   "Acme Corporation"',
        }
        invented = {
            "claim": "b",
            "call_id": "c2",
            "quote": "returns the tier as a number",
        }
        missing = {"claim": "c", "call_id": "zz", "quote": "whatever text here"}
        short = {"claim": "d", "call_id": "c2", "quote": "A-17"}
        result = verify_claims([good, invented, missing, short], runs)
        assert [c.verified for c in result] == [True, False, False, False]
        assert result[2].why == "no such call" and result[3].why == "quote too short"

    def test_evidence_class_is_decided_in_code(self):
        probes = [{"verified": True}, {"verified": True}]
        assert evidence_class_of(probes, 2)[0] == "A"
        assert evidence_class_of(probes, 1)[0] == "B"
        assert evidence_class_of([], 0)[0] == "B"
        assert evidence_class_of([], 0, reference=True)[0] == "A"

    def test_statistics(self):
        assert bootstrap_ci([0.5] * 8) == (0.5, 0.5)
        lo, hi = bootstrap_ci([0.2, 0.3, 0.25, 0.35, 0.3, 0.2])
        assert 0 < lo < hi < 0.5 and bootstrap_ci([1.0, 0.0]) == bootstrap_ci(
            [1.0, 0.0]
        )
        assert fisher_one_sided(0, 12, 0, 12) == 1.0
        assert fisher_one_sided(8, 12, 1, 12) < 0.01
        lo, hi = wilson(8, 10)
        assert 0.48 < lo < 0.8 < hi < 0.96

    def test_approvers(self):
        assert check_approver("agent", "x")
        assert check_approver("gate:promotion-v1", "x")
        assert check_approver("admin-1", "admin-1")
        assert check_approver("admin-1", "learner") is None

    def test_decide_is_a_pure_function_of_the_numbers(self):
        def comp(with_s, without_s, with_r, without_r, n=8):
            return compare(
                [[with_s] * 2] * n,
                [[without_s] * 2] * n,
                [[with_r] * 2] * n,
                [[without_r] * 2] * n,
            )

        assert decide(comp(1.0, 1.0, 2, 5)) == []  # same score, far fewer rounds
        assert decide(comp(1.0, 0.5, 4, 4)) == []  # better score
        assert decide(comp(1.0, 1.0, 4, 4))  # no gain
        assert any("worse" in r for r in decide(comp(0.4, 1.0, 2, 5)))
        assert decide(comp(1.0, 1.0, 2, 5, n=3))  # too few tasks
        verdict, why = decide_class_b(comp(1.0, 1.0, 2, 5))
        assert verdict == "needs_review"
        assert decide_class_b(comp(0.4, 1.0, 2, 5))[0] == "fail"
        assert Thresholds().margin == 0.10


class TestTheGateAndTheJob:
    async def test_a_cited_skill_that_cuts_rounds_is_promoted_and_visible(
        self, clock, ids, sandbox
    ):
        banks = FixedBank(tasks())
        services, model = build(
            clock,
            ids,
            sandbox,
            {
                "propose": proposal(),
                "lint": {"blocks": []},
                "outcome": {"accomplished": True},
            },
            runner=candidate_named_runner(
                lambda t, e: TaskResult(
                    1.0, rounds=2, tokens=800, loaded=("account-lookup",)
                ),
                lambda t, e: TaskResult(1.0, rounds=5, tokens=2000),
            ),
            banks=banks,
        )
        await write_run(services.store, "r1", "find Acme", STEPS)
        report = await services.learning.learner.run_pass(SCOPE)
        assert (report.staged, report.promoted, report.rejected) == (1, 1, 0)
        entry = (
            await services.learning.skills.record(SCOPE, "account-lookup")
        ).active_entry
        assert entry.gate["evidence_class"] == "A" and entry.gate["verdict"] == "pass"
        assert entry.gate["report"]["comparison"]["rounds_rel"] < -0.5
        assert entry.by == "learner" and entry.provenance["runs"] == ["r1"]
        assert "account-lookup" in await services.learning.skills.visible(SCOPE)
        assert banks.excluded[0] == ("r1",)  # held out from what it learned from

    async def test_unverifiable_claims_make_class_b_which_waits_for_a_person(
        self, clock, ids, sandbox
    ):
        bad = proposal()
        bad["skills"][0]["claims"][0]["quote"] = "a sentence the tool never said"
        services, _ = build(
            clock,
            ids,
            sandbox,
            {"propose": bad, "lint": {"blocks": []}, "propose_repair": {"claims": []}},
            runner=candidate_named_runner(
                lambda t, e: TaskResult(1.0, rounds=2, loaded=("account-lookup",)),
                lambda t, e: TaskResult(1.0, rounds=5),
            ),
            banks=FixedBank(tasks()),
        )
        await write_run(services.store, "r1", "find Acme", STEPS)
        report = await services.learning.learner.run_pass(SCOPE)
        assert report.needs_review == 1 and report.promoted == 0
        entry = (
            await services.learning.skills.record(SCOPE, "account-lookup")
        ).entries[0]
        assert (
            entry.state is SkillState.NEEDS_REVIEW
            and entry.gate["evidence_class"] == "B"
        )
        assert await services.learning.skills.visible(SCOPE) == {}
        # a person promotes it, bound to the hash they saw
        await services.learning.skills.approve(
            SCOPE,
            "account-lookup",
            1,
            approver="admin-1",
            expected_hash=entry.version.hash,
        )
        assert "account-lookup" in await services.learning.skills.visible(SCOPE)

    async def test_a_skill_that_makes_things_worse_is_rejected_even_without_evidence(
        self, clock, ids, sandbox
    ):
        bad = proposal()
        bad["skills"][0]["claims"] = []
        services, _ = build(
            clock,
            ids,
            sandbox,
            {"propose": bad, "lint": {"blocks": []}},
            runner=candidate_named_runner(
                lambda t, e: TaskResult(0.2, rounds=6, loaded=("account-lookup",)),
                lambda t, e: TaskResult(1.0, rounds=5),
            ),
            banks=FixedBank(tasks()),
        )
        await write_run(services.store, "r1", "find Acme", STEPS)
        report = await services.learning.learner.run_pass(SCOPE)
        assert report.rejected == 1
        record = await services.learning.skills.record(SCOPE, "account-lookup")
        assert record.entries[0].state is SkillState.REJECTED
        assert "worse" in " ".join(record.entries[0].gate["reasons"])

    async def test_a_class_a_skill_with_no_gain_is_rejected(self, clock, ids, sandbox):
        services, _ = build(
            clock,
            ids,
            sandbox,
            {"propose": proposal(), "lint": {"blocks": []}},
            runner=candidate_named_runner(
                lambda t, e: TaskResult(1.0, rounds=5, loaded=("account-lookup",)),
                lambda t, e: TaskResult(1.0, rounds=5),
            ),
            banks=FixedBank(tasks()),
        )
        await write_run(services.store, "r1", "find Acme", STEPS)
        report = await services.learning.learner.run_pass(SCOPE)
        assert report.rejected == 1 and report.promoted == 0

    async def test_neighbour_regression_and_stolen_routing_block_a_skill(
        self, clock, ids, sandbox
    ):
        neigh = [
            BankTask(f"n{i}", "book a meeting", skill="calendar-booking")
            for i in range(8)
        ]

        def with_skill(task, epoch):
            if task.skill == "calendar-booking":  # it hijacks the neighbours' tasks
                return TaskResult(0.2, rounds=5, loaded=("account-lookup",))
            return TaskResult(1.0, rounds=2, loaded=("account-lookup",))

        def without(task, epoch):
            return TaskResult(1.0, rounds=5, loaded=("calendar-booking",))

        services, _ = build(
            clock,
            ids,
            sandbox,
            {"propose": proposal(), "lint": {"blocks": []}},
            runner=candidate_named_runner(with_skill, without),
            banks=FixedBank(tasks(), neigh),
        )
        await write_run(services.store, "r1", "find Acme", STEPS)
        report = await services.learning.learner.run_pass(SCOPE)
        assert report.rejected == 1
        reasons = (
            (await services.learning.skills.record(SCOPE, "account-lookup"))
            .entries[0]
            .gate["reasons"]
        )
        assert any("neighbours" in r for r in reasons)

    async def test_a_lint_block_by_the_judge_stops_before_any_comparison(
        self, clock, ids, sandbox
    ):
        ran = []

        async def runner(task, library, epoch):
            ran.append(1)
            return TaskResult(1.0)

        services, model = build(
            clock,
            ids,
            sandbox,
            {
                "propose": proposal(),
                "lint": {
                    "blocks": [
                        {"code": "instance_specific", "message": "Acme is hard-coded"}
                    ]
                },
            },
            runner=runner,
            banks=FixedBank(tasks()),
        )
        await write_run(services.store, "r1", "find Acme", STEPS)
        report = await services.learning.learner.run_pass(SCOPE)
        assert report.rejected == 1 and not ran
        assert (
            "instance_specific"
            in (await services.learning.skills.record(SCOPE, "account-lookup"))
            .entries[0]
            .gate["reasons"][0]
        )

    async def test_a_credential_in_a_proposal_is_blocked_in_code(
        self, clock, ids, sandbox
    ):
        leaky = proposal(body=GOOD_BODY + "\napi_key = 'sk-abcdefghijklmnopqrstuvwx'")
        services, model = build(clock, ids, sandbox, {"propose": leaky})
        await write_run(services.store, "r1", "find Acme", STEPS)
        report = await services.learning.learner.run_pass(SCOPE)
        assert report.blocked == 1 and report.staged == 0
        assert await services.learning.skills.record(SCOPE, "account-lookup") is None

    async def test_without_a_runner_the_skill_waits_for_a_person(
        self, clock, ids, sandbox
    ):
        services, _ = build(
            clock, ids, sandbox, {"propose": proposal(), "lint": {"blocks": []}}
        )
        await write_run(services.store, "r1", "find Acme", STEPS)
        report = await services.learning.learner.run_pass(SCOPE)
        assert report.needs_review == 1

    async def test_a_pass_is_idempotent_and_skips_runs_that_teach_nothing(
        self, clock, ids, sandbox
    ):
        services, model = build(
            clock, ids, sandbox, {"propose": {"skills": []}, "lint": {"blocks": []}}
        )
        await write_run(services.store, "r1", "hi", STEPS)
        await write_run(services.store, "r2", "hello", [], answer="hi", rounds=1)
        await write_run(services.store, "r3", "x", STEPS, reason="error")
        first = await services.learning.learner.run_pass(SCOPE)
        assert (
            first.scanned == 3
            and first.learned_from == 1
            and model.count("propose") == 1
        )
        second = await services.learning.learner.run_pass(SCOPE)
        assert second.scanned == 0 and model.count("propose") == 1

    async def test_the_pass_is_cost_bounded_and_resumes(self, clock, ids, sandbox):
        cfg = LearningConfig(pass_token_budget=200, max_runs_per_pass=10)
        services, model = build(
            clock,
            ids,
            sandbox,
            {"propose": {"skills": []}, "lint": {"blocks": []}},
            config=cfg,
        )
        learner = services.learning.learner
        learner.runs_per_call = 1
        for i in range(4):
            await write_run(services.store, f"r{i}", "q", STEPS)
        first = await learner.run_pass(SCOPE)
        assert first.stopped == "token budget reached"
        assert model.count("propose") < 4
        rest = await learner.run_pass(SCOPE)  # the unlearned runs are still there
        assert rest.scanned >= 1

    async def test_the_daily_budget_stops_the_learner(self, clock, ids, sandbox):
        cfg = LearningConfig(pass_token_budget=10_000, daily_token_budget=100)
        services, model = build(
            clock, ids, sandbox, {"propose": {"skills": []}}, config=cfg
        )
        learner = services.learning.learner
        learner.runs_per_call = 1
        await write_run(services.store, "r1", "q", STEPS)
        await learner.run_pass(SCOPE)
        await write_run(services.store, "r2", "q", STEPS)
        again = await learner.run_pass(SCOPE)
        assert (
            again.stopped == "daily token budget spent" and model.count("propose") == 1
        )

    async def test_outcomes_are_counted_by_code_and_a_failing_skill_is_archived_reversibly(
        self, clock, ids, sandbox
    ):
        services, model = build(
            clock,
            ids,
            sandbox,
            {"propose": {"skills": []}, "outcome": {"accomplished": False}},
        )
        skills = services.learning.skills
        v = await skills.propose(
            SCOPE,
            name="account-lookup",
            description="d",
            when_to_use="w",
            tags=[],
            body=GOOD_BODY,
            by="learner",
        )
        await skills.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate:promotion-v1")
        for i in range(5):
            await write_run(
                services.store,
                f"r{i}",
                "q",
                [],
                answer="could not",
                rounds=1,
                skills=[("account-lookup", v)],
            )
        report = await services.learning.learner.run_pass(SCOPE)
        assert report.outcomes == 5 and report.archived == 1
        record = await skills.record(SCOPE, "account-lookup")
        assert record.entries[0].state is SkillState.ARCHIVED
        assert record.entries[0].outcomes.harmful == 5
        assert await skills.visible(SCOPE) == {}
        await skills.move(SCOPE, "account-lookup", 1, SkillState.ACTIVE, by="admin-1")
        assert "account-lookup" in await skills.visible(SCOPE)

    async def test_the_learner_never_writes_outside_the_scope_it_read(
        self, clock, ids, sandbox
    ):
        services, _ = build(
            clock, ids, sandbox, {"propose": proposal(), "lint": {"blocks": []}}
        )
        await write_run(services.store, "r1", "find Acme", STEPS)
        await services.learning.learner.run_pass(SCOPE)
        assert await services.store.read_log(SCOPE.tenant_scope()) == []
        assert Actor("learner").agent == "learner"


class TestCitationRepair:
    async def _run(self, clock, ids, sandbox, repaired):
        bad = proposal()
        bad["skills"][0]["claims"][0]["quote"] = "a sentence the tool never said"
        services, model = build(
            clock,
            ids,
            sandbox,
            {"propose": bad, "lint": {"blocks": []}, "propose_repair": repaired},
            runner=candidate_named_runner(
                lambda t, e: TaskResult(1.0, rounds=2, loaded=("account-lookup",)),
                lambda t, e: TaskResult(1.0, rounds=5),
            ),
            banks=FixedBank(tasks()),
        )
        await write_run(services.store, "r1", "find Acme", STEPS)
        report = await services.learning.learner.run_pass(SCOPE)
        entry = (
            await services.learning.skills.record(SCOPE, "account-lookup")
        ).entries[0]
        return report, entry, model

    async def test_a_misquoted_claim_that_the_output_supports_is_repaired_and_verified(
        self, clock, ids, sandbox
    ):
        fixed = {
            "claims": [
                {
                    "claim": "search takes the exact legal name",
                    "call_id": "c2",
                    "quote": '"legal_name": "Acme Corporation"',
                }
            ]
        }
        report, entry, model = await self._run(clock, ids, sandbox, fixed)
        assert model.count("propose_repair") == 1
        assert entry.gate["evidence_class"] == "A" and report.promoted == 1

    async def test_an_invented_quote_is_never_accepted(self, clock, ids, sandbox):
        invented = {
            "claims": [
                {
                    "claim": "search takes the exact legal name",
                    "call_id": "c2",
                    "quote": "the tool said something else entirely",
                }
            ]
        }
        report, entry, _ = await self._run(clock, ids, sandbox, invented)
        assert entry.gate["evidence_class"] == "B" and report.promoted == 0
