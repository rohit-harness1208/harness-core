"""More of the ToolStore contract, run against every backend: conflicts the model
can act on, racing writers, idempotent retries, promotion to the tenant, replay,
migration between stores, and a concurrency stress run."""

import asyncio
import json

import pytest
from store_support import BACKENDS, StoreKit
from test_adaptive_store import ACTOR, USER, activate, draft, make_version, move

from control_plane.agent.adaptive.domain.errors import (
    AlreadyExists,
    ConcurrencyConflict,
    IllegalTransition,
    IntegrityError,
    NotPermitted,
    ToolNotFound,
)
from control_plane.agent.adaptive.domain.events import (
    Actor,
    Event,
    RunStarted,
    ToolVersionEvent,
)
from control_plane.agent.adaptive.domain.projection import (
    fold,
    record_to_json,
)
from control_plane.agent.adaptive.domain.promotion import (
    PromotionDecision,
    plan_promotion,
)
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolTest, ToolVersion
from control_plane.agent.adaptive.store import FileToolStore, MemoryToolStore
from control_plane.agent.adaptive.testing import FakeClock


@pytest.fixture(params=BACKENDS)
def kit(request, tmp_path):
    kit = StoreKit(request.param, tmp_path)
    yield kit
    kit.dispose()


def named(name, number=1, text="x"):
    return ToolVersion.build(
        name=name,
        number=number,
        description="d",
        code=f"def run(args, ctx):\n    return {{'context': '{text}'}}\n",
        args_schema={"type": "object", "properties": {}},
        tests=[ToolTest.build("t", {}, {"contains": text})],
    )


def install(version, tag, by="u1", deprecate=None):
    """The events of a gated install: draft, tested, [deprecate old], active."""
    n = version.number
    tool = version.name
    events = [
        Event(
            f"{tag}-d",
            ToolVersionEvent(
                tool, n, version.hash, "draft", by=by, content=version.to_dict()
            ),
        ),
        Event(f"{tag}-t", ToolVersionEvent(tool, n, version.hash, "tested", by=by)),
    ]
    if deprecate is not None:
        events.append(
            Event(
                f"{tag}-dep",
                ToolVersionEvent(tool, deprecate.number, deprecate.hash, "deprecated"),
            )
        )
    events.append(Event(f"{tag}-a", ToolVersionEvent(tool, n, version.hash, "active")))
    return events


class TestConflicts:
    async def test_conflict_names_what_changed_and_how_to_recover(self, kit):
        store = kit()
        v = make_version()
        await store.append(
            USER, [draft(v, "d1")], actor=ACTOR, expected_catalog_version=0
        )
        with pytest.raises(ConcurrencyConflict) as error:
            await store.append(
                USER,
                [move(v, "tested", "t1")],
                actor=ACTOR,
                expected_catalog_version=0,
            )
        assert "my_tool" in error.value.message
        assert "read it again" in error.value.hint
        assert error.value.code == "conflict"

    async def test_retry_of_a_landed_append_is_not_a_conflict(self, kit):
        """The caller lost the response of an append that did land and retries
        with the same ids and the same expected version: it gets the stored
        events back instead of a spurious conflict."""
        store = kit()
        v = make_version()
        events = [draft(v, "d1"), move(v, "tested", "t1")]
        first = await store.append(
            USER, events, actor=ACTOR, expected_catalog_version=0
        )
        again = await store.append(
            USER, events, actor=ACTOR, expected_catalog_version=0
        )
        assert again == first
        assert [e.seq for e in await store.read_log(USER)] == [1, 2]

    async def test_idempotent_append_leaves_no_hole_in_the_chain(self, kit):
        """harness-next D-1: re-appending an id advanced the sequence and broke
        the chain. Here a mix of stored and new ids, repeated, stays gapless and
        every later append still chains (``read_log`` verifies the chain)."""
        store = kit()
        for round_ in range(3):
            await store.append(
                USER,
                [Event("same", RunStarted()), Event(f"new{round_}", RunStarted())],
                actor=ACTOR,
            )
        log = await store.read_log(USER)
        assert [e.seq for e in log] == [1, 2, 3, 4]
        assert [e.prev_hash for e in log[1:]] == [e.hash for e in log[:-1]]

    async def test_duplicate_id_inside_one_batch_is_stored_once(self, kit):
        store = kit()
        result = await store.append(
            USER, [Event("dup", RunStarted()), Event("dup", RunStarted())], actor=ACTOR
        )
        assert result[0] == result[1]
        assert [e.seq for e in await store.read_log(USER)] == [1]

    async def test_same_event_id_is_independent_per_scope(self, kit):
        store = kit()
        for scope in (USER, Scope("t1", "u2"), Scope("t2", "u1"), Scope("t1")):
            await store.append(scope, [Event("same", RunStarted())], actor=ACTOR)
            assert [e.seq for e in await store.read_log(scope)] == [1]

    @pytest.mark.parametrize("writers", [2, 8])
    async def test_racing_creates_of_one_tool_exactly_one_wins(self, kit, writers):
        store = kit()

        async def create(i):
            v = named("shared_tool", 1, f"writer{i}")
            try:
                await store.append(
                    USER, install(v, f"w{i}"), actor=ACTOR, expected_catalog_version=0
                )
                return "won"
            except ConcurrencyConflict as error:
                return error

        results = await asyncio.gather(*(create(i) for i in range(writers)))
        assert results.count("won") == 1
        losers = [r for r in results if r != "won"]
        assert len(losers) == writers - 1
        assert all("shared_tool" in e.message and e.hint for e in losers)
        snapshot = await store.load(USER)
        assert snapshot.catalog_version == 3
        assert snapshot.records["shared_tool"].active is not None
        assert [e.seq for e in await store.read_log(USER)] == [1, 2, 3]

    async def test_racing_without_expected_version_never_corrupts(self, kit):
        """No optimistic lock: the second create is an illegal move (version 1
        does not follow an existing one), never a second active version."""
        store = kit()

        async def create(i):
            v = named("shared_tool", 1, f"writer{i}")
            try:
                await store.append(USER, install(v, f"w{i}"), actor=ACTOR)
                return "won"
            except IllegalTransition:
                return "illegal"

        results = await asyncio.gather(*(create(i) for i in range(6)))
        assert results.count("won") == 1
        assert (await store.load(USER)).records["shared_tool"].active is not None


class TestPromotion:
    ADMIN = PromotionDecision("admin-1", "admin", "useful to everyone")

    async def seeded(self, kit):
        store = kit()
        v = named("team_tool", 1, "mine")
        await store.append(USER, install(v, "u"), actor=ACTOR)
        return store, v

    async def promote(self, store, v, decision=None, pid="p1"):
        return await store.promote(
            USER,
            "team_tool",
            v.hash,
            decision or self.ADMIN,
            promotion_id=pid,
            actor=Actor("adaptive", "run-9"),
        )

    async def test_admin_decision_copies_the_tool_to_the_tenant(self, kit):
        store, v = await self.seeded(kit)
        result = await self.promote(store, v)
        assert (result.tenant_version, result.replayed) == (1, False)
        tenant = (await store.load(USER.tenant_scope())).records["team_tool"]
        assert tenant.active.hash == v.hash and tenant.active.number == 1
        # the user keeps theirs; another user of the tenant does not get it
        assert (await store.load(USER)).records["team_tool"].active == v
        assert dict((await store.load(Scope("t1", "u2"))).records) == {}

    async def test_the_decision_is_an_event_in_both_logs(self, kit):
        store, v = await self.seeded(kit)
        await self.promote(store, v)
        user_log = [e for e in await store.read_log(USER) if e.type == "tool_promotion"]
        tenant_log = [
            e
            for e in await store.read_log(USER.tenant_scope())
            if e.type == "tool_promotion"
        ]
        for (event,) in (user_log, tenant_log):
            body = json.loads(event.body_json)
            assert body["approver"] == "admin-1" and body["role"] == "admin"
            assert body["author"] == "u1" and body["hash"] == v.hash
            assert event.run_id == "run-9"

    @pytest.mark.parametrize(
        "decision",
        [
            PromotionDecision("agent", "admin"),
            PromotionDecision("adaptive", "admin"),
            PromotionDecision("Learner", "admin"),
            PromotionDecision("u1", "admin"),  # the owner
            PromotionDecision("admin-1", "member"),
            PromotionDecision("", "admin"),
        ],
    )
    async def test_only_a_distinct_admin_can_decide(self, kit, decision):
        store, v = await self.seeded(kit)
        with pytest.raises(NotPermitted):
            await self.promote(store, v, decision)
        assert dict((await store.load(USER.tenant_scope())).records) == {}
        assert not [e for e in await store.read_log(USER) if e.type == "tool_promotion"]

    async def test_the_author_cannot_approve_even_if_not_the_owner(self, kit):
        store = kit()
        v = named("team_tool", 1, "mine")
        await store.append(USER, install(v, "u", by="worker-7"), actor=ACTOR)
        with pytest.raises(NotPermitted):
            await self.promote(store, v, PromotionDecision("worker-7", "admin"))

    async def test_only_the_active_version_and_known_tools_promote(self, kit):
        store, v = await self.seeded(kit)
        with pytest.raises(NotPermitted):
            await store.promote(
                USER, "team_tool", "0" * 64, self.ADMIN, promotion_id="p", actor=ACTOR
            )
        with pytest.raises(ToolNotFound):
            await store.promote(
                USER, "nope_tool", v.hash, self.ADMIN, promotion_id="p", actor=ACTOR
            )
        with pytest.raises(NotPermitted):  # tenant scope itself cannot promote
            await store.promote(
                USER.tenant_scope(),
                "team_tool",
                v.hash,
                self.ADMIN,
                promotion_id="p",
                actor=ACTOR,
            )

    async def test_promotion_is_idempotent_by_id(self, kit):
        store, v = await self.seeded(kit)
        first = await self.promote(store, v)
        again = await self.promote(store, v)
        assert (again.tenant_version, again.replayed) == (first.tenant_version, True)
        assert (
            len(await store.read_log(USER.tenant_scope())) == 5
        )  # promo, draft, tested x2, active
        with pytest.raises(AlreadyExists):  # a new id, same content: nothing to do
            await self.promote(store, v, pid="p2")

    async def test_a_newer_user_version_replaces_the_tenant_copy(self, kit):
        store, v1 = await self.seeded(kit)
        await self.promote(store, v1)
        v2 = named("team_tool", 2, "better")
        await store.append(USER, install(v2, "u2", deprecate=v1), actor=ACTOR)
        result = await self.promote(store, v2, pid="p2")
        assert result.tenant_version == 2
        record = (await store.load(USER.tenant_scope())).records["team_tool"]
        assert record.active.hash == v2.hash
        assert [e.status.value for e in record.entries] == ["deprecated", "active"]

    async def test_a_retry_after_a_half_applied_promotion_finishes_it(self, kit):
        """The tenant copy landed, the user's decision event did not (a crash
        between two calls): the retry completes it and nothing is stored twice."""
        store, v = await self.seeded(kit)
        record = (await store.load(USER)).records["team_tool"]
        plan = plan_promotion(
            USER,
            "team_tool",
            v.hash,
            self.ADMIN,
            "p1",
            user_record=record,
            tenant_record=None,
            author="u1",
        )
        await store.append(USER.tenant_scope(), plan.tenant_events, actor=ACTOR)
        assert not [e for e in await store.read_log(USER) if e.type == "tool_promotion"]
        again = await self.promote(store, v)
        assert again.replayed
        assert (
            len([e for e in await store.read_log(USER) if e.type == "tool_promotion"])
            == 1
        )
        assert len(await store.read_log(USER.tenant_scope())) == 5


class TestReplay:
    async def build_history(self, store):
        v1, v2 = named("alpha_tool", 1, "a1"), named("alpha_tool", 2, "a2")
        other = named("beta_tool", 1, "b1")
        await store.append(USER, install(v1, "a1"), actor=ACTOR)
        await store.append(USER, [Event("run", RunStarted())], actor=ACTOR)
        await store.append(USER, install(other, "b1"), actor=ACTOR)
        await store.append(USER, install(v2, "a2", deprecate=v1), actor=ACTOR)
        await store.append(
            USER,
            [Event("del", ToolVersionEvent("beta_tool", 1, other.hash, "deleted"))],
            actor=ACTOR,
        )
        await store.append(
            USER,
            [Event("back", ToolVersionEvent("beta_tool", 1, other.hash, "active"))],
            actor=ACTOR,
        )

    async def test_folding_the_log_reproduces_the_state_byte_for_byte(self, kit):
        store = kit()
        await self.build_history(store)
        snapshot = await store.load(USER)
        log = await store.read_log(USER)
        records, version = fold(USER, log)
        served = {n: record_to_json(r) for n, r in snapshot.records.items()}
        replayed = {n: record_to_json(r) for n, r in records.items()}
        assert served == replayed and snapshot.catalog_version == version
        assert [e.seq for e in log] == list(range(1, len(log) + 1))
        # and a reference in-memory store fed the same events folds identically
        reference = MemoryToolStore(FakeClock())
        await reference.append(
            USER,
            [Event(e.id, e.body) for e in log],
            actor=ACTOR,
        )
        ref = await reference.load(USER)
        assert {n: record_to_json(r) for n, r in ref.records.items()} == served

    async def test_a_second_instance_reads_the_same_bytes(self, kit):
        if not kit.persistent:
            pytest.skip("memory is per object")
        first = kit()
        await self.build_history(first)
        second = kit()
        a, b = await first.load(USER), await second.load(USER)
        assert {n: record_to_json(r) for n, r in a.records.items()} == {
            n: record_to_json(r) for n, r in b.records.items()
        }
        assert await first.read_log(USER) == await second.read_log(USER)


class TestMigration:
    async def test_file_store_migrates_to_every_other_store_verbatim(
        self, kit, tmp_path
    ):
        source = FileToolStore(tmp_path / "source", FakeClock())
        await activate(source, USER)
        await source.append(USER, [Event("run", RunStarted())], actor=ACTOR)
        await activate(source, Scope("t1"), text="shared")
        target = kit()
        for scope in source.scopes():
            added = await target.import_log(scope, await source.read_log(scope))
            assert added == len(await source.read_log(scope))
        for scope in source.scopes():
            assert await target.read_log(scope) == await source.read_log(scope)
            moved, original = await target.load(scope), await source.load(scope)
            assert {n: record_to_json(r) for n, r in moved.records.items()} == {
                n: record_to_json(r) for n, r in original.records.items()
            }
        # new work chains on after the imported events
        await target.append(USER, [Event("after", RunStarted())], actor=ACTOR)
        assert [e.seq for e in await target.read_log(USER)] == [1, 2, 3, 4, 5]

    async def test_import_is_repeatable_and_extends_a_prefix(self, kit, tmp_path):
        source = FileToolStore(tmp_path / "source", FakeClock())
        await activate(source, USER)
        target = kit()
        log = await source.read_log(USER)
        assert await target.import_log(USER, log[:2]) == 2
        assert await target.import_log(USER, log) == len(log) - 2
        assert await target.import_log(USER, log) == 0

    async def test_import_refuses_a_different_history_and_a_broken_log(
        self, kit, tmp_path
    ):
        source = FileToolStore(tmp_path / "source", FakeClock())
        await activate(source, USER)
        target = kit()
        await target.append(USER, [Event("mine", RunStarted())], actor=ACTOR)
        with pytest.raises(IntegrityError):
            await target.import_log(USER, await source.read_log(USER))
        broken = await source.read_log(USER)
        with pytest.raises(IntegrityError):
            await kit().import_log(Scope("t9", "u9"), broken[1:])
        with pytest.raises(IntegrityError):  # a log moved to another scope
            await kit().import_log(Scope("t9", "u9"), broken)


class TestStress:
    """Many writers on shared tools: every update lands exactly once, the
    chain stays gapless and the cached fold equals a fold of the log."""

    WORKERS = 16
    ROUNDS = 5
    NAMES = [f"shared_tool_{i}" for i in range(4)]

    async def worker(self, store, scope, w, stats):
        for r in range(self.ROUNDS):
            name = self.NAMES[(w + r) % len(self.NAMES)]
            for attempt in range(200):
                snap = await store.load(scope)
                record = snap.records.get(name)
                number = record.next_number if record else 1
                v = named(name, number, f"w{w}r{r}")
                old = record.active if record else None
                tag = f"{scope.key}-{w}-{r}-{attempt}"
                try:
                    await store.append(
                        scope,
                        install(v, tag, by=f"u{w}", deprecate=old),
                        actor=Actor("adaptive", f"run-{w}"),
                        expected_catalog_version=snap.catalog_version,
                    )
                    stats["won"] += 1
                    stats["per_tool"][name] += 1
                    break
                except ConcurrencyConflict:
                    stats["conflicts"] += 1
            else:  # pragma: no cover
                raise AssertionError("starved")

    async def test_parallel_creates_and_updates_on_shared_tools(self, kit):
        store = kit()
        scopes = [USER, Scope("t1", "u2")]
        stats = {"won": 0, "conflicts": 0, "per_tool": {n: 0 for n in self.NAMES}}
        per_scope = [
            {"won": 0, "conflicts": 0, "per_tool": {n: 0 for n in self.NAMES}}
            for _ in scopes
        ]
        await asyncio.gather(
            *(
                self.worker(store, scope, w, per_scope[i])
                for i, scope in enumerate(scopes)
                for w in range(self.WORKERS)
            )
        )
        for scope, stats in zip(scopes, per_scope):
            assert stats["won"] == self.WORKERS * self.ROUNDS
            snap = await store.load(scope)
            log = await store.read_log(scope)  # verifies the whole chain
            assert [e.seq for e in log] == list(range(1, len(log) + 1))
            for name in self.NAMES:
                record = snap.records[name]
                assert len(record.entries) == stats["per_tool"][name]
                actives = [e for e in record.entries if e.status.value == "active"]
                assert len(actives) == 1 and actives[0].version.number == len(
                    record.entries
                )
            tool_events = [e for e in log if e.type == "tool_version"]
            assert snap.catalog_version == len(tool_events)
            records, version = fold(scope, log)
            assert {n: record_to_json(r) for n, r in records.items()} == {
                n: record_to_json(r) for n, r in snap.records.items()
            }
        conflicts = sum(s_["conflicts"] for s_ in per_scope)
        print(f"stress[{kit.kind}]: conflicts={conflicts}")
        assert conflicts > 0 or (kit.kind in ("memory", "file"))
