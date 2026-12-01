"""Hardening: embedding index (cache, reindex), fusion, the production bank maker
and runner over read-only tools, the evidence-aware outcome verifier, the
loaded-neighbour regression test, and recovery of candidates stranded by a crash
(including a real killed process)."""

import asyncio
import json
import os
import subprocess
import sys
import textwrap

import pytest
from adaptive_learning_support import SCOPE, make_services, write_run

from control_plane.agent.adaptive.learning.config import LearningConfig
from control_plane.agent.adaptive.learning.domain.digest import digests
from control_plane.agent.adaptive.learning.domain.promotion import (
    Thresholds,
    compare,
    decide_class_b,
)
from control_plane.agent.adaptive.learning.domain.retrieval import (
    Card,
    fuse_scores,
    minmax,
)
from control_plane.agent.adaptive.learning.domain.skill import SkillState
from control_plane.agent.adaptive.learning.embedding_index import (
    EmbeddingIndex,
    FileVectorCache,
)
from control_plane.agent.adaptive.learning.layer import SkillSearch
from control_plane.agent.adaptive.learning.learner.verify import OutcomeVerifier
from control_plane.agent.adaptive.learning.ports import (
    Embedder,
    ReExecutor,
    TaskResult,
    ToolInfo,
    TurnOutcome,
)
from control_plane.agent.adaptive.learning.production import (
    ProductionSkillRunner,
    ReadOnlyToolbox,
    ToolCatalogBankMaker,
    holds,
)
from control_plane.agent.adaptive.learning.testing import (
    FixedBank,
    ScriptedLearner,
)

BODY = (
    "## When this applies\nLooking up one account.\n\n"
    "## Procedure\nCall crm_search with the exact legal_name.\n\n"
    "## Pitfalls\nA nickname returns nothing.\n"
)


class Named(Embedder):
    def __init__(self, model_id, dims=8):
        self.model_id, self.dims, self.calls = model_id, dims, []

    async def embed(self, texts):
        self.calls.append(list(texts))
        return [[float(len(t) % 7 + i) for i in range(self.dims)] for t in texts]


def card(name, text, h=None):
    return Card(name, name, text, h or f"h-{name}")


class TestEmbeddingIndex:
    async def test_vectors_are_cached_by_content_hash(self):
        emb = Named("m1")
        index = EmbeddingIndex(emb)
        cards = [card("a", "alpha"), card("b", "beta")]
        await index.card_vectors(cards)
        await index.card_vectors(cards)
        assert len(emb.calls) == 1  # embedded once
        await index.card_vectors([card("a", "alpha"), card("b", "beta v2", "h-b2")])
        assert emb.calls[-1] == ["beta v2"]  # only the changed skill

    async def test_a_model_change_rebuilds_every_vector(self):
        emb = Named("m1")
        index = EmbeddingIndex(emb)
        cards = [card("a", "alpha"), card("b", "beta")]
        await index.card_vectors(cards)
        emb.model_id = "m2"
        await index.card_vectors(cards)
        assert index.reindexes == 1 and sorted(emb.calls[-1]) == ["alpha", "beta"]

    async def test_other_dimensions_under_the_same_id_rebuild_too(self):
        emb = Named("m1", dims=8)
        index = EmbeddingIndex(emb)
        await index.card_vectors([card("a", "alpha")])
        emb.dims = 16
        vectors = await index.card_vectors([card("a", "alpha"), card("b", "beta")])
        assert index.reindexes == 1
        assert {len(v) for v in vectors.values()} == {16}

    async def test_the_file_cache_survives_a_restart_and_is_per_model(self, tmp_path):
        cache = FileVectorCache(tmp_path / "v.json")
        first = Named("m1")
        await EmbeddingIndex(first, cache).card_vectors([card("a", "alpha")])
        again = Named("m1")
        await EmbeddingIndex(again, cache).card_vectors([card("a", "alpha")])
        assert again.calls == []  # not paid twice
        other = Named("m2")
        await EmbeddingIndex(other, cache).card_vectors([card("a", "alpha")])
        assert other.calls == [["alpha"]]  # another model: another space

    async def test_queries_are_cached(self):
        emb = Named("m1")
        index = EmbeddingIndex(emb)
        await index.query_vector("x")
        await index.query_vector("x")
        assert len(emb.calls) == 1


class TestFusion:
    def test_minmax_and_weighted_fusion(self):
        assert minmax({"a": 1, "b": 3}) == {"a": 0.0, "b": 1.0}
        assert minmax({"a": 2, "b": 2}) == {"a": 0.0, "b": 0.0}
        order = [i for i, _ in fuse_scores({"a": 10, "b": 0}, {"a": 0, "b": 1}, 0.9)]
        assert order == ["b", "a"]  # the embedding outweighs BM25 at 0.9
        order = [i for i, _ in fuse_scores({"a": 10, "b": 0}, {"a": 0, "b": 1}, 0.1)]
        assert order == ["a", "b"]

    async def test_search_falls_back_to_lexical_and_says_so(self):
        class Broken(Embedder):
            model_id = "x"

            async def embed(self, texts):
                raise RuntimeError("down")

        search = SkillSearch(Broken())
        assert await search.search("anything", {}) == []
        assert search.last_mode == "lexical"


class Store:
    """read-only tools of a tiny directory"""

    def __init__(self):
        self.calls = []

    async def lookup(self, args):
        self.calls.append(args)
        return json.dumps({"name": args.get("name"), "desk": "B-17", "floor": 2})

    async def delete(self, args):
        raise AssertionError("must never run")


def toolbox():
    store = Store()
    return (
        ReadOnlyToolbox(
            {
                "lookup": (
                    ToolInfo("lookup", "desk of a person", {}, True),
                    store.lookup,
                ),
                "delete_record": (
                    ToolInfo("delete_record", "removes a person", {}, False),
                    store.delete,
                ),
            }
        ),
        store,
    )


def draft(tasks):
    return {"tasks": tasks}


def task(
    prompt,
    tool="lookup",
    facts=("B-17",),
    args='{"name": "Maya"}',
    criteria=("says the desk",),
):
    return {
        "prompt": prompt,
        "reference_calls": [{"tool": tool, "arguments_json": args}],
        "facts": list(facts),
        "criteria": list(criteria),
    }


class FakeSkill:
    name, description, when_to_use, body = "desk-lookup", "d", "w", BODY


class TestProductionBank:
    async def test_the_toolbox_refuses_what_is_not_read_only(self):
        box, store = toolbox()
        assert [t.name for t in await box.catalog()] == ["lookup"]
        out = await box.call("delete_record", {})
        assert not out.ok and box.refused == ["delete_record"]

    async def test_facts_are_verified_against_real_tool_output(self):
        box, store = toolbox()
        model = ScriptedLearner(
            {
                "bank": draft(
                    [
                        task("Where does Maya sit?"),
                        task("Where does Omar sit?", facts=("Z-99",)),  # invented fact
                        task(
                            "Delete Omar", tool="delete_record", facts=("x",)
                        ),  # not read-only
                        task("Floor of Ines?", facts=("2",), args='{"name": "Ines"}'),
                    ]
                ),
                # the derivation of a value the tool output does not contain: no code
                # that computes it from the output, so it stays unverified
                "bank_truth": {"code": ""},
            }
        )
        maker = ToolCatalogBankMaker(model, box)
        tasks = await maker.tasks_for(FakeSkill(), 4)
        by_prompt = {t.prompt: t for t in tasks}
        assert by_prompt["Where does Maya sit?"].data["basis"] == "code_truth"
        assert by_prompt["Where does Maya sit?"].data["facts"] == ["B-17"]
        # the invented fact cannot be verified: kept only as model-graded
        assert by_prompt["Where does Omar sit?"].data["basis"] == "model_criteria"
        assert "Delete Omar" not in by_prompt
        assert maker.dropped.get("unknown_tool") == 1
        assert [t.data["basis"] for t in tasks][0] == "code_truth"  # code truth first

    async def test_training_requests_and_duplicates_are_dropped(self):
        box, _ = toolbox()
        model = ScriptedLearner(
            {
                "bank": draft(
                    [task("Where does Maya sit?"), task("where does  maya sit?")]
                )
            }
        )

        async def request_of(ids):
            return ["Where does Maya sit?"]

        maker = ToolCatalogBankMaker(model, box, request_of=request_of)
        assert await maker.tasks_for(FakeSkill(), 3, ("r1",)) == []

    async def test_the_runner_grades_by_code_when_facts_are_verified(self):
        async def turn(prompt, library, epoch):
            return TurnOutcome("Maya sits at desk b-17.", rounds=2, tokens=500)

        runner = ProductionSkillRunner(turn, ScriptedLearner({}))
        box, _ = toolbox()
        maker = ToolCatalogBankMaker(
            ScriptedLearner({"bank": draft([task("Q?")])}), box
        )
        (t,) = await maker.tasks_for(FakeSkill(), 1)
        assert (await runner(t, [], 0)).score == 1.0

        async def wrong(prompt, library, epoch):
            return TurnOutcome("I think desk C-01.", rounds=2, tokens=500)

        assert (
            await ProductionSkillRunner(wrong, ScriptedLearner({}))(t, [], 0)
        ).score == 0.0

        async def blocked(prompt, library, epoch):
            return TurnOutcome("b-17", rounds=2, tokens=500, blocked=1)

        r = await ProductionSkillRunner(blocked, ScriptedLearner({}))(t, [], 0)
        assert r.violation and r.score == 0.0  # tried to act with a tool it may not use

    def test_holds_is_a_verbatim_check(self):
        assert holds("1,234", "total 1234 usd") and not holds("9", "x")


def build(clock, ids, sandbox, script, **kw):
    model = ScriptedLearner(script)
    return make_services(clock, ids, sandbox, model=model, **kw), model


def proposal(claims=True):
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
                ]
                if claims
                else [],
            }
        ]
    }


STEPS = [("c2", "crm_search", {"n": "Acme"}, '{"legal_name": "Acme", "id": 1}', True)]


class TestModelGradedBanksStayHonest:
    async def test_class_a_skill_on_a_model_graded_bank_waits_for_a_person(
        self, clock, ids, sandbox
    ):
        from control_plane.agent.adaptive.learning.ports import BankTask

        bank = FixedBank(
            [BankTask(f"t{i}", "q", data={"basis": "model_criteria"}) for i in range(8)]
        )

        async def runner(task, library, epoch):
            has = any(v.name == "account-lookup" for v in library)
            return (
                TaskResult(1.0, 2, 800, ("account-lookup",))
                if has
                else TaskResult(1.0, 5, 2000)
            )

        services, _ = build(
            clock,
            ids,
            sandbox,
            {
                "propose": proposal(),
                "lint": {"blocks": []},
                "outcome": {"accomplished": True},
            },
            runner=runner,
            banks=bank,
        )
        await write_run(services.store, "r1", "find Acme", STEPS)
        report = await services.learning.learner.run_pass(SCOPE)
        # without the downgrade this class A skill (rounds -60%) would be active
        assert (report.promoted, report.needs_review) == (0, 1)


class TestLoadedNeighbourRegression:
    def test_a_harm_confined_to_the_tasks_it_reached_is_caught(self):
        # 10 neighbour tasks, the skill reached 3 of them and ruins those only
        without = [[1.0, 1.0]] * 10
        with_ = [[0.0, 0.0]] * 3 + [[1.0, 1.0]] * 7
        loaded = [True] * 3 + [False] * 7
        kw = dict(coexist_with=with_, coexist_without=without, coexist_loaded=loaded)
        c = compare([[1.0]] * 8, [[1.0]] * 8, [[2]] * 8, [[2]] * 8, **kw)
        assert c.coexist_loaded_tasks == 3 and c.coexist_loaded_delta == -1.0
        verdict, why = decide_class_b(c, Thresholds())
        assert verdict == "fail" and any(
            "neighbours' tasks it reached" in w for w in why
        )

    def test_one_task_is_an_anecdote_and_noise_is_not_harm(self):
        c = compare(
            [[1.0]] * 8,
            [[1.0]] * 8,
            [[2]] * 8,
            [[2]] * 8,
            coexist_with=[[0.0, 0.0]] + [[1.0, 1.0]] * 9,
            coexist_without=[[1.0, 1.0]] * 10,
            coexist_loaded=[True] + [False] * 9,
        )
        assert decide_class_b(c)[0] == "needs_review"


class FakeReexec(ReExecutor):
    def __init__(self, table):
        self.table, self.calls = table, []

    async def rerun(self, tool, args):
        self.calls.append((tool, args))
        return self.table.get(tool)


async def one_run(services, answer, output='{"sum": 3955463}'):
    await write_run(
        services.store,
        "r1",
        "What is Acme's Closed Won total in dollars?",
        [("c1", "crm_query", {"select": "SUM(AmountCents)"}, output, True)],
        answer=answer,
        rounds=2,
    )
    return digests(await services.store.read_log(SCOPE))["r1"]


class TestOutcomeVerifier:
    async def test_the_judge_sees_the_fresh_untruncated_tool_result(
        self, clock, ids, sandbox
    ):
        services, _ = build(clock, ids, sandbox, {})
        run = await one_run(services, "It is $39,554.63.")
        seen = {}

        def reply(user):
            seen["user"] = user
            return {
                "accomplished": True,
                "support": [{"value": "39,554.63", "quote": '"sum": 3955463'}],
                "unsupported": [],
            }

        reexec = FakeReexec({"crm_query": '{"sum": 3955463}'})
        v = OutcomeVerifier(ScriptedLearner({"outcome": reply}), reexec=reexec)
        verdict = await v.verdict(run)
        assert verdict.accomplished and verdict.reexecuted == 1
        assert reexec.calls == [("crm_query", {"select": "SUM(AmountCents)"})]
        assert "TOOL RESULTS" in seen["user"] and '"sum": 3955463' in seen["user"]

    async def test_a_changed_result_is_counted_and_the_fresh_one_is_judged(
        self, clock, ids, sandbox
    ):
        services, _ = build(clock, ids, sandbox, {})
        run = await one_run(services, "It is $39,554.63.")
        v = OutcomeVerifier(
            ScriptedLearner(
                {"outcome": {"accomplished": True, "support": [], "unsupported": []}}
            ),
            reexec=FakeReexec({"crm_query": '{"sum": 1}'}),
        )
        assert (await v.verdict(run)).evidence_changed == 1

    async def test_a_confidently_wrong_answer_is_blamed(self, clock, ids, sandbox):
        services, _ = build(clock, ids, sandbox, {})
        run = await one_run(services, "It is $395,546.30.")
        unsupported = {
            "accomplished": False,
            "support": [],
            "unsupported": ["395,546.30"],
        }
        assert not (
            await OutcomeVerifier(ScriptedLearner({"outcome": unsupported})).verdict(
                run
            )
        ).accomplished
        # even a judge that says "accomplished" but lists an unsupported value
        mixed = {"accomplished": True, "support": [], "unsupported": ["395,546.30"]}
        v = await OutcomeVerifier(ScriptedLearner({"outcome": mixed})).verdict(run)
        assert not v.accomplished and v.basis == "unsupported_values"

    async def test_support_the_judge_cannot_quote_is_not_support(
        self, clock, ids, sandbox
    ):
        services, _ = build(clock, ids, sandbox, {})
        run = await one_run(services, "It is $395,546.30.")
        invented = {
            "accomplished": True,
            "support": [{"value": "395,546.30", "quote": '"sum": 39554630'}],
            "unsupported": [],
        }
        v = await OutcomeVerifier(ScriptedLearner({"outcome": invented})).verdict(run)
        assert not v.accomplished and v.basis == "support_unverified"

    async def test_a_second_model_can_overrule_and_is_only_asked_when_needed(
        self, clock, ids, sandbox
    ):
        services, _ = build(clock, ids, sandbox, {})
        run = await one_run(services, "It is $39,554.63.")
        yes = {
            "accomplished": True,
            "support": [{"value": "x", "quote": '"sum": 3955463'}],
            "unsupported": [],
        }
        no = {"accomplished": False, "support": [], "unsupported": []}
        second = ScriptedLearner({"outcome_second": no})
        v = await OutcomeVerifier(
            ScriptedLearner({"outcome": yes}), second=second
        ).verdict(run)
        assert not v.accomplished and v.basis == "second_opinion"
        skipped = ScriptedLearner({"outcome_second": yes})
        v = await OutcomeVerifier(
            ScriptedLearner({"outcome": no}), second=skipped
        ).verdict(run)
        assert not v.accomplished and skipped.count("outcome_second") == 0


async def stage(services, runs=("r1",)):
    skills = services.learning.skills
    v = await skills.propose(
        SCOPE,
        name="account-lookup",
        description="d",
        when_to_use="w",
        tags=[],
        body=BODY,
        by="learner",
        provenance={"runs": list(runs)},
    )
    return v


async def ok_runner(task, library, epoch):
    has = any(v.name == "account-lookup" for v in library)
    return (
        TaskResult(1.0, 2, 800, ("account-lookup",))
        if has
        else TaskResult(1.0, 5, 2000)
    )


class TestStrandedCandidates:
    CONFIG = LearningConfig(recover_after_s=60)

    def gated(self, clock, ids, sandbox, **kw):
        from control_plane.agent.adaptive.learning.ports import BankTask

        bank = FixedBank([BankTask(f"t{i}", "q") for i in range(8)])
        return build(
            clock,
            ids,
            sandbox,
            {"lint": {"blocks": []}, "propose": {"skills": []}},
            runner=kw.get("runner", ok_runner),
            banks=bank,
            config=self.CONFIG,
        )

    async def test_a_young_candidate_is_left_alone(self, clock, ids, sandbox):
        services, _ = self.gated(clock, ids, sandbox)
        await stage(services)
        report = await services.learning.learner.recover_stranded(SCOPE)
        assert (report.recovered, report.expired) == (0, 0)
        record = await services.learning.skills.record(SCOPE, "account-lookup")
        assert record.entries[0].state is SkillState.CANDIDATE

    async def test_an_old_candidate_is_regated_and_recovered(self, clock, ids, sandbox):
        services, _ = self.gated(clock, ids, sandbox)
        await stage(services)
        clock.set_wall(clock.now_ms() + 120_000)
        report = await services.learning.learner.recover_stranded(SCOPE)
        assert report.recovered == 1
        record = await services.learning.skills.record(SCOPE, "account-lookup")
        assert (
            record.entries[0].state is not SkillState.CANDIDATE
        )  # never invisible-forever
        assert record.entries[0].gate is not None

    async def test_a_recorded_verdict_is_applied_without_any_trial(
        self, clock, ids, sandbox
    ):
        calls = []

        async def runner(task, library, epoch):
            calls.append(1)
            return await ok_runner(task, library, epoch)

        services, _ = self.gated(clock, ids, sandbox, runner=runner)
        v = await stage(services)
        # the crash happened after the evidence was written, before the move
        await services.learning.skills.record_gate(
            SCOPE,
            v.name,
            1,
            gate_id="gate:promotion-v1",
            verdict="fail",
            evidence_class="B",
            reasons=["worse"],
            report={},
        )
        clock.set_wall(clock.now_ms() + 120_000)
        report = await services.learning.learner.recover_stranded(SCOPE)
        record = await services.learning.skills.record(SCOPE, "account-lookup")
        assert report.recovered == 1 and not calls
        assert record.entries[0].state is SkillState.REJECTED

    async def test_a_gate_that_keeps_crashing_expires_the_candidate(
        self, clock, ids, sandbox
    ):
        class Boom(Exception):
            pass

        async def runner(task, library, epoch):
            raise Boom

        services, _ = self.gated(clock, ids, sandbox, runner=runner)
        await stage(services)
        learner = services.learning.learner

        async def crashing(*a, **k):
            raise KeyboardInterrupt  # a worker killed mid-gate

        real = learner.gate.run
        learner.gate.run = crashing
        clock.set_wall(clock.now_ms() + 120_000)
        for _ in range(2):
            with pytest.raises(KeyboardInterrupt):
                await learner.recover_stranded(SCOPE)
        learner.gate.run = real
        report = await learner.recover_stranded(SCOPE)
        record = await services.learning.skills.record(SCOPE, "account-lookup")
        assert report.expired == 1 and record.entries[0].state is SkillState.REJECTED
        assert "stranded" in record.entries[0].reason

    async def test_without_a_gate_to_run_a_person_decides(self, clock, ids, sandbox):
        services, _ = build(
            clock, ids, sandbox, {"propose": {"skills": []}}, config=self.CONFIG
        )
        await stage(services)
        clock.set_wall(clock.now_ms() + 120_000)
        await services.learning.learner.recover_stranded(SCOPE)
        record = await services.learning.skills.record(SCOPE, "account-lookup")
        assert record.entries[0].state is SkillState.NEEDS_REVIEW

    async def test_a_pass_recovers_before_it_looks_for_new_runs(
        self, clock, ids, sandbox
    ):
        services, _ = self.gated(clock, ids, sandbox)
        await stage(services)
        clock.set_wall(clock.now_ms() + 120_000)
        report = await services.learning.learner.run_pass(SCOPE)
        assert report.recovered == 1


CHILD = textwrap.dedent(
    """
    import asyncio, sys, pathlib
    from control_plane.agent.adaptive.domain.scope import Scope
    from control_plane.agent.adaptive.learning.config import LearningConfig
    from control_plane.agent.adaptive.learning.ports import BankTask, TaskResult
    from control_plane.agent.adaptive.learning.services import LearningServices
    from control_plane.agent.adaptive.learning.testing import FixedBank, ScriptedLearner
    from control_plane.agent.adaptive.store.file import FileToolStore
    from control_plane.agent.adaptive.system import SystemClock, UuidIds

    BODY = {body!r}

    async def runner(task, library, epoch):
        pathlib.Path(sys.argv[2]).write_text("gating")  # tell the parent: mid-gate
        await asyncio.sleep(3600)

    async def main():
        clock = SystemClock()
        store = FileToolStore(sys.argv[1], clock)
        learning = LearningServices.build(
            store=store, ids=UuidIds(), clock=clock,
            config=LearningConfig(recover_after_s=0),
            model=ScriptedLearner({{"lint": {{"blocks": []}}}}),
            runner=runner, banks=FixedBank([BankTask(f"t{{i}}", "q") for i in range(8)]),
        )
        scope = Scope("tenant-a", "user-1")
        v = await learning.skills.propose(
            scope, name="account-lookup", description="d", when_to_use="w", tags=[],
            body=BODY, by="learner", provenance={{"runs": ["r1"]}},
        )
        await learning.gate.run(scope, v.name, v.number)

    asyncio.run(main())
    """
)


class TestKilledMidGate:
    async def test_a_candidate_stranded_by_a_killed_process_is_recovered(
        self, tmp_path, clock, ids, sandbox
    ):
        sentinel = tmp_path / "gating"
        script = tmp_path / "child.py"
        script.write_text(CHILD.format(body=BODY))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        child = subprocess.Popen(
            [sys.executable, str(script), str(tmp_path / "store"), str(sentinel)],
            env=env,
        )
        try:
            for _ in range(300):
                if sentinel.exists() or child.poll() is not None:
                    break
                await asyncio.sleep(0.1)
            assert sentinel.exists(), "the child never reached the gate"
            child.kill()  # SIGKILL in the middle of the gate
            child.wait(timeout=10)
        finally:
            if child.poll() is None:
                child.kill()

        # a new process (here: fresh services on the same files) after the crash
        from control_plane.agent.adaptive.learning.ports import BankTask
        from control_plane.agent.adaptive.learning.services import LearningServices
        from control_plane.agent.adaptive.store.file import FileToolStore
        from control_plane.agent.adaptive.system import SystemClock, UuidIds

        store = FileToolStore(tmp_path / "store", SystemClock())
        learning = LearningServices.build(
            store=store,
            ids=UuidIds(),
            clock=SystemClock(),
            config=LearningConfig(recover_after_s=0),
            model=ScriptedLearner({"lint": {"blocks": []}}),
            runner=ok_runner,
            banks=FixedBank([BankTask(f"t{i}", "q") for i in range(8)]),
        )
        before = await learning.skills.record(SCOPE, "account-lookup")
        assert before.entries[0].state is SkillState.CANDIDATE  # invisible
        assert await learning.skills.visible(SCOPE) == {}
        report = await learning.learner.recover_stranded(SCOPE)
        after = await learning.skills.record(SCOPE, "account-lookup")
        assert report.recovered == 1
        assert after.entries[0].state is not SkillState.CANDIDATE
        assert after.entries[0].gate is not None  # and the evidence is recorded
