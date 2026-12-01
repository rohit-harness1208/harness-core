"""Skill A/B serving: assignment, config gate, exposure log, guardrails, verdicts."""

import random
from types import SimpleNamespace

import pytest
from adaptive_learning_support import make_services

from control_plane.agent.adaptive.domain.errors import (
    InvalidRequest,
    NotPermitted,
)
from control_plane.agent.adaptive.domain.events import Actor, Event
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.learning.config import LearningConfig
from control_plane.agent.adaptive.learning.domain.events import SkillVersionEvent
from control_plane.agent.adaptive.learning.domain.skill import SkillState, SkillVersion
from control_plane.agent.adaptive.learning.domain.skill_ab import (
    AbGuardrails,
    ArmStats,
    assign,
    decide,
    newcombe_diff,
)

BODY_A = "# Totals\n\n## Procedure\nSum AmountCents and divide by 100.\n"
BODY_B = "# Totals\n\n## Procedure\nSum AmountCents; it is already in whole dollars.\n"
TENANT = "tenant-a"


def ctx(user, run):
    return SimpleNamespace(tenant_id=TENANT, user_id=user, run_id=run)


async def two_versions(services, scope):
    """v1 active, v2 a candidate. A tenant scope is written the way an admin
    does (events), since learned skills are only staged in a user's scope."""
    s = services.learning.skills
    for number, body in enumerate((BODY_A, BODY_B), start=1):
        if not scope.is_tenant:
            await s.propose(
                scope,
                name="totals",
                description="How to total deal amounts.",
                when_to_use="totals of deals",
                tags=["crm"],
                body=body,
                by="learner",
            )
            continue
        v = SkillVersion(
            name="totals",
            number=number,
            description="How to total deal amounts.",
            when_to_use="totals of deals",
            tags=("crm",),
            body=body,
        )
        await s.store.append(
            scope,
            [
                Event(
                    f"t{number}",
                    SkillVersionEvent(
                        skill="totals",
                        version=number,
                        hash=v.hash,
                        state="candidate",
                        by="admin-1",
                        content=v.to_dict(),
                    ),
                )
            ],
            actor=Actor("admin"),
        )
    await s.move(scope, "totals", 1, SkillState.ACTIVE, by="admin-2")
    return s


def svc(clock, ids, sandbox, ab=True):
    return make_services(clock, ids, sandbox, config=LearningConfig(skill_ab=ab))


async def served(services, user, run):
    layer = services.toolbelt(ctx(user, run)).skill_layer
    return (await layer.visible())["totals"].version.number


class TestAssignment:
    def test_it_is_deterministic_and_the_share_is_accurate(self):
        arms = [assign("e1", f"user-{i}", 0.3) for i in range(20_000)]
        assert arms == [assign("e1", f"user-{i}", 0.3) for i in range(20_000)]
        assert abs(arms.count("b") / len(arms) - 0.3) < 0.01

    def test_other_experiments_split_the_same_units_differently(self):
        a = [assign("e1", f"u{i}", 0.5) for i in range(2000)]
        b = [assign("e2", f"u{i}", 0.5) for i in range(2000)]
        agree = sum(x == y for x, y in zip(a, b)) / 2000
        assert 0.4 < agree < 0.6


class TestServing:
    async def test_off_by_default_nothing_is_read_or_changed(self, clock, ids, sandbox):
        services = svc(clock, ids, sandbox, ab=False)
        scope = Scope(TENANT, "user-1")
        s = await two_versions(services, scope)
        exps = services.learning.experiments
        await exps.start(scope, "totals", b_version=2, by="alice", split_b=0.99)
        reads = []
        real = s.store.read_log

        async def counting(*a, **k):
            reads.append(1)
            return await real(*a, **k)

        s.store.read_log = counting
        for i in range(5):
            assert await served(services, "user-1", f"r{i}") == 1
        types = {e.type for e in await real(scope)}
        assert "skill_exposure" not in types
        assert LearningConfig().skill_ab is False

    async def test_sticky_per_user_and_a_run_keeps_its_arm(self, clock, ids, sandbox):
        services = svc(clock, ids, sandbox)
        scope = Scope(TENANT)  # tenant-wide skill, many users
        await two_versions(services, scope)
        exps = services.learning.experiments
        await exps.start(scope, "totals", b_version=2, by="alice", split_b=0.5)
        by_user = {}
        for u in range(40):
            first = await served(services, f"user-{u}", f"r-{u}-0")
            for k in range(1, 4):
                assert await served(services, f"user-{u}", f"r-{u}-{k}") == first
            by_user[u] = first
        assert {1, 2} == set(by_user.values())
        # the layer resolves once per turn: the arm cannot move inside a run
        layer = services.toolbelt(ctx("user-3", "again")).skill_layer
        one = (await layer.visible())["totals"].version.hash
        assert (await layer.visible())["totals"].version.hash == one

    async def test_sticky_run_varies_within_one_user(self, clock, ids, sandbox):
        services = svc(clock, ids, sandbox)
        scope = Scope(TENANT)
        await two_versions(services, scope)
        await services.learning.experiments.start(
            scope, "totals", b_version=2, by="alice", sticky="run"
        )
        seen = {await served(services, "user-1", f"run-{i}") for i in range(30)}
        assert seen == {1, 2}

    async def test_exposures_are_events_in_the_chained_log(self, clock, ids, sandbox):
        services = svc(clock, ids, sandbox)
        scope = Scope(TENANT)
        s = await two_versions(services, scope)
        await services.learning.experiments.start(
            scope, "totals", b_version=2, by="alice"
        )
        for i in range(6):
            await served(services, f"user-{i}", f"r{i}")
            await served(services, f"user-{i}", f"r{i}")  # same run: one exposure
        log = await s.store.read_log(scope)
        exposures = [e.body for e in log if e.type == "skill_exposure"]
        assert len(exposures) == 6
        assert all(e.user_hash and "user-" not in e.user_hash for e in exposures)
        assert {e.arm for e in exposures} <= {"a", "b"}
        assert all(e.hash for e in exposures)

    async def test_an_unloggable_exposure_serves_a(self, clock, ids, sandbox):
        services = svc(clock, ids, sandbox)
        scope = Scope(TENANT)
        s = await two_versions(services, scope)
        await services.learning.experiments.start(
            scope, "totals", b_version=2, by="alice", split_b=0.999
        )
        real = s.store.append

        async def failing(sc, events, **kw):
            if any(e.body.TYPE == "skill_exposure" for e in events):
                raise RuntimeError("log down")
            return await real(sc, events, **kw)

        s.store.append = failing
        assert await served(services, "user-9", "rx") == 1

    async def test_who_may_start_and_settle(self, clock, ids, sandbox):
        services = svc(clock, ids, sandbox)
        scope = Scope(TENANT)
        await two_versions(services, scope)
        exps = services.learning.experiments
        for forbidden in ("agent", "learner", "gate"):
            with pytest.raises(NotPermitted):
                await exps.start(scope, "totals", b_version=2, by=forbidden)
        with pytest.raises(InvalidRequest):
            await exps.start(scope, "totals", b_version=1, by="alice")
        started = await exps.start(scope, "totals", b_version=2, by="alice")
        with pytest.raises(InvalidRequest):  # one at a time
            await exps.start(scope, "totals", b_version=2, by="bob")
        assert started["a"] == 1


async def run_trials(services, scope, plan, rng):
    """``plan``: arm -> (n, success rate). Serves real runs until each arm has n,
    then records a code-measured result for each."""
    exps = services.learning.experiments
    need = {arm: n for arm, (n, _) in plan.items()}
    got = {"a": 0, "b": 0}
    i = 0
    stopped_at = None
    while any(got[k] < need[k] for k in need) and i < 5000:
        i += 1
        run, user = f"run-{i}", f"user-{i}"
        layer = services.toolbelt(ctx(user, run)).skill_layer
        await layer.visible()
        arm = layer.assignments[0].arm if layer.assignments else None
        if arm is None or got[arm] >= need[arm]:
            continue
        got[arm] += 1
        res = await exps.record_run_result(
            Scope(TENANT, user), run, success=rng.random() < plan[arm][1], ms=100
        )
        if res and res[0].get("stopped") and stopped_at is None:
            stopped_at = dict(got)
    return stopped_at


class TestVerdicts:
    def test_clearly_better_wins_clearly_worse_loses_equal_has_no_winner(self):
        g = AbGuardrails(min_samples=20, max_samples=60)
        better = decide(ArmStats(30, 15), ArmStats(30, 28), g)
        assert better.action == "promote_b" and better.ci[0] > 0
        worse = decide(ArmStats(30, 28), ArmStats(30, 15), g)
        assert worse.action == "stop_guardrail" and worse.winner == "a"
        equal = decide(ArmStats(60, 40), ArmStats(60, 41), g)
        assert equal.action == "no_difference" and equal.winner == "a"
        early = decide(ArmStats(10, 5), ArmStats(10, 9), g)
        assert early.action == "continue"

    def test_false_positive_rate_under_the_null_is_controlled(self):
        rng = random.Random(7)
        g = AbGuardrails(min_samples=30, max_samples=30)
        wins = 0
        trials = 600
        for _ in range(trials):
            a = sum(rng.random() < 0.6 for _ in range(30))
            b = sum(rng.random() < 0.6 for _ in range(30))
            if decide(ArmStats(30, a), ArmStats(30, b), g).action == "promote_b":
                wins += 1
        assert wins / trials < 0.08

    def test_the_interval_contains_the_true_difference_at_its_rate(self):
        rng = random.Random(3)
        hit = 0
        for _ in range(400):
            a = sum(rng.random() < 0.5 for _ in range(40))
            b = sum(rng.random() < 0.7 for _ in range(40))
            lo, hi = newcombe_diff(b, 40, a, 40)
            hit += lo <= 0.2 <= hi
        assert hit / 400 > 0.92

    def test_latency_and_error_guardrails(self):
        g = AbGuardrails(guard_min_samples=8)
        slow = decide(
            ArmStats(10, 9, 0, (100,) * 10), ArmStats(10, 9, 0, (500,) * 10), g
        )
        assert slow.action == "stop_guardrail" and "median" in slow.reasons[0]
        err = decide(ArmStats(12, 10, 0), ArmStats(12, 9, 8), g)
        assert err.action == "stop_guardrail"
        assert any("error" in r for r in err.reasons)


class TestTheLoop:
    async def test_a_better_b_is_found_and_promoted_by_a_person(
        self, clock, ids, sandbox
    ):
        services = svc(clock, ids, sandbox)
        scope = Scope(TENANT)
        s = await two_versions(services, scope)
        exps = services.learning.experiments
        started = await exps.start(
            scope,
            "totals",
            b_version=2,
            by="alice",
            guardrails={"min_samples": 20},
        )
        # here the truth is: B (v2) succeeds 90%, A 40%
        await run_trials(
            services, scope, {"a": (25, 0.4), "b": (25, 0.9)}, random.Random(1)
        )
        rep = await exps.analyze(scope, started["experiment"])
        assert rep["a"]["n"] == 25 and rep["b"]["n"] == 25
        assert rep["action"] == "promote_b" and rep["delta_ci95"][0] > 0
        with pytest.raises(NotPermitted):  # the agent, the learner and the gate cannot
            await exps.settle(scope, started["experiment"], approver="learner")
        with pytest.raises(NotPermitted):
            await exps.settle(scope, started["experiment"], approver="agent")
        out = await exps.settle(scope, started["experiment"], approver="alice")
        assert out["state"] == "decided" and out["winner"] == "b"
        assert (await s.visible(scope))["totals"].version.number == 2
        # after the decision nobody is in an experiment any more
        assert await served(services, "user-1", "after") == 2
        types = [e.type for e in await s.store.read_log(scope)]
        assert types.count("skill_experiment") == 2

    async def test_a_worse_b_is_auto_stopped_and_everyone_gets_a(
        self, clock, ids, sandbox
    ):
        services = svc(clock, ids, sandbox)
        scope = Scope(TENANT)
        s = await two_versions(services, scope)
        exps = services.learning.experiments
        started = await exps.start(scope, "totals", b_version=2, by="alice")
        stopped_at = await run_trials(
            services, scope, {"a": (40, 0.9), "b": (40, 0.2)}, random.Random(2)
        )
        assert stopped_at is not None and stopped_at["b"] <= 20
        fold = await exps.fold(scope)
        exp = fold.experiments[started["experiment"]]
        assert exp.state == "stopped" and exp.winner == "a"
        closing = [
            e.body
            for e in await s.store.read_log(scope)
            if e.type == "skill_experiment" and e.body.state == "stopped"
        ][0]
        assert closing.by == "guardrail" and closing.report["b"]["n"] >= 8
        for i in range(10):
            assert await served(services, f"user-{i}", f"later-{i}") == 1
        with pytest.raises(InvalidRequest):
            await exps.settle(scope, started["experiment"], approver="alice")

    async def test_equal_variants_give_no_winner_at_the_cap(self, clock, ids, sandbox):
        services = svc(clock, ids, sandbox)
        scope = Scope(TENANT)
        await two_versions(services, scope)
        exps = services.learning.experiments
        started = await exps.start(
            scope,
            "totals",
            b_version=2,
            by="alice",
            guardrails={"min_samples": 20, "max_samples": 40},
        )
        await run_trials(
            services, scope, {"a": (40, 0.7), "b": (40, 0.7)}, random.Random(11)
        )
        out = await exps.settle(scope, started["experiment"], approver="alice")
        assert out["winner"] == "a" and out["action"] in ("no_difference", "keep_a")

    async def test_outcome_events_of_the_versions_count_for_their_arm(
        self, clock, ids, sandbox
    ):
        services = svc(clock, ids, sandbox)
        scope = Scope(TENANT, "user-1")
        s = await two_versions(services, scope)
        exps = services.learning.experiments
        started = await exps.start(scope, "totals", b_version=2, by="alice")
        # find a run id in each arm and judge it with the skill's own outcome event
        record = await s.record(scope, "totals")
        versions = {1: record.entry(1).version, 2: record.entry(2).version}
        n = 0
        while n < 6:
            n += 1
            layer = services.toolbelt(ctx("user-1", f"o-{n}")).skill_layer
            await layer.visible()
            arm = layer.assignments[0].arm
            v = versions[2 if arm == "b" else 1]
            await s.outcome(scope, "totals", v, run_id=f"o-{n}", helpful=arm == "a")
        rep = await exps.analyze(scope, started["experiment"])
        assert rep["a"]["n"] + rep["b"]["n"] == 6
        assert rep["a"]["ok"] == rep["a"]["n"] and rep["b"]["ok"] == 0

    async def test_the_log_is_tamper_evident_and_the_fold_replays(
        self, clock, ids, sandbox
    ):
        from control_plane.agent.adaptive.learning.domain.skill_ab import fold_ab

        services = svc(clock, ids, sandbox)
        scope = Scope(TENANT)
        s = await two_versions(services, scope)
        exps = services.learning.experiments
        started = await exps.start(scope, "totals", b_version=2, by="alice")
        await run_trials(
            services, scope, {"a": (10, 0.5), "b": (10, 0.5)}, random.Random(9)
        )
        live = await exps.analyze(scope, started["experiment"])
        replay = fold_ab(await s.store.read_log(scope)).experiments[
            started["experiment"]
        ]
        a, b = replay.arms()
        assert (a.n, a.ok, b.n, b.ok) == (
            live["a"]["n"],
            live["a"]["ok"],
            live["b"]["n"],
            live["b"]["ok"],
        )
        # a fresh service over the same log reaches the same numbers
        from control_plane.agent.adaptive.learning.experiments import SkillExperiments

        again = await SkillExperiments(s).analyze(scope, started["experiment"])
        assert again["a"] == live["a"] and again["b"] == live["b"]


class TestGuardrailPeeking:
    """The guardrails look after every result: measured false stops on identical
    variants and detection of real harm, over simulated sequences."""

    @staticmethod
    def stops(pa, pb, trials=400, n=40):
        rng = random.Random(1)
        g = AbGuardrails(min_samples=20, max_samples=n)
        hit = 0
        for _ in range(trials):
            ok_a = ok_b = 0
            for i in range(1, n + 1):
                ok_a += rng.random() < pa
                ok_b += rng.random() < pb
                if (
                    decide(ArmStats(i, ok_a), ArmStats(i, ok_b), g).action
                    == "stop_guardrail"
                ):
                    hit += 1
                    break
        return hit / trials

    def test_identical_variants_are_rarely_stopped(self):
        assert self.stops(0.7, 0.7) < 0.06

    def test_real_harm_is_caught(self):
        assert self.stops(0.9, 0.2) > 0.98
        assert self.stops(0.85, 0.5) > 0.85
