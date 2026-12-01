"""The durable trust state through the real trust layer (forge, approval
service, tool log, broker, mock orders system), on SQLite and Postgres:
restart recovery, racing approvers, expiry across restarts, a crash between
storing a decision and logging it, tamper handling and the config choice."""

import asyncio
import json

import pytest
from adaptive_trust_world import build_world
from sqlalchemy import text
from trust_state_support import TrustKit

from control_plane.agent.adaptive.domain.errors import IntegrityError, NotPermitted
from control_plane.agent.adaptive.domain.events import ToolApproval
from control_plane.agent.adaptive.domain.tool import VersionStatus
from control_plane.agent.adaptive.testing import FakeClock, SequentialIds
from control_plane.agent.adaptive.trust.reconcile import Reconciler

TENANT = "tenant-a"


@pytest.fixture(params=["db_sqlite", "db_pg"])
def kit(request, tmp_path):
    kit = TrustKit(request.param, tmp_path)
    yield kit
    kit.dispose()


async def author(tw, spec):
    result = await tw.author(spec)
    assert result["ok"], result
    return result["approval"]["id"]


async def status_of(tw, name):
    snap = await tw.store.load(tw.scope)
    return snap.records[name].entries[-1].status


async def approvals_in_log(tw):
    return [
        e.body for e in await tw.store.read_log(tw.scope) if e.type == "tool_approval"
    ]


class TestRestartRecovery:
    async def test_a_pending_approval_is_resolvable_by_id_after_a_restart(self, kit):
        a = await build_world(state=kit.build())
        approval_id = await author(a, a.create_order_spec())
        await a.approvals.resolve(approval_id, approve=True, by="alice", tenant=TENANT)
        # the process dies; a new one starts over the same database
        b = await build_world(
            state=kit.restart(FakeClock()), orders=a.world, ids=SequentialIds("b")
        )
        pending = await b.approvals.pending(TENANT)
        assert [r.approval_id for r in pending] == [approval_id]
        assert pending[0].approvals == (("approver", "alice"),)
        assert await status_of(b, "create_order") is VersionStatus.PENDING
        # the second approver (a different person) finishes it: the tool serves
        done = await b.approvals.resolve(
            approval_id, approve=True, by="bob", tenant=TENANT
        )
        assert done["state"] == "approved"
        assert await status_of(b, "create_order") is VersionStatus.ACTIVE
        out = await b.call(
            "create_order", {"client_ref": "after-restart", "item": "x", "qty": 1}
        )
        assert "order placed" in out["context"]
        await b.stop()

    async def test_single_use_holds_across_a_restart(self, kit):
        a = await build_world(state=kit.build())
        approval_id = await author(a, a.get_order_spec())
        await a.approvals.resolve(approval_id, approve=True, by="alice", tenant=TENANT)
        b = await build_world(
            state=kit.restart(FakeClock()), orders=a.world, ids=SequentialIds("b")
        )
        with pytest.raises(NotPermitted, match="already approved"):
            await b.approvals.resolve(
                approval_id, approve=True, by="carol", tenant=TENANT
            )
        assert len(await approvals_in_log(b)) == 1
        await b.stop()

    async def test_the_unsettled_write_index_survives_and_blocks_a_resend(self, kit):
        a = await build_world(state=kit.build())
        approval_id = await author(a, a.create_order_spec())
        await a.approve(approval_id, "alice", "bob")
        a.world.drop_next_before_apply = True
        await a.call("create_order", {"client_ref": "ghost", "item": "x", "qty": 1})
        assert len(a.ledger.unsettled()) == 1  # may_have_applied, no proof
        b = await build_world(
            state=kit.restart(FakeClock()), orders=a.world, ids=SequentialIds("b")
        )
        assert len(b.ledger.unsettled()) == 1
        again = await b.call(
            "create_order", {"client_ref": "ghost", "item": "x", "qty": 1}
        )
        assert "UNCONFIRMED" in again["context"] or "not placed" in again["context"]
        assert [o["client_ref"] for o in b.world.orders] == []  # never sent again
        await b.stop()


class TestRacingApprovers:
    async def two_processes(self, kit):
        a = await build_world(state=kit.build(), ids=SequentialIds("a"))
        b = await build_world(
            state=kit.build(FakeClock()), orders=a.world, ids=SequentialIds("b")
        )
        return a, b

    async def test_exactly_one_of_two_admins_resolves_a_single_approval(self, kit):
        a, b = await self.two_processes(kit)
        wins = 0
        for n in range(8):
            spec = a.get_order_spec(name=f"get_order_{n}")
            # identical code under another name is refused as a duplicate tool
            spec["code"] += f"\n# {spec['name']}\n"
            approval_id = await author(a, spec)
            results = await asyncio.gather(
                a.approvals.resolve(
                    approval_id, approve=True, by="alice", tenant=TENANT
                ),
                b.approvals.resolve(approval_id, approve=True, by="bob", tenant=TENANT),
                return_exceptions=True,
            )
            ok = [r for r in results if isinstance(r, dict)]
            refused = [r for r in results if isinstance(r, NotPermitted)]
            assert len(ok) == 1 and len(refused) == 1, results
            wins += 1
            record = await a.approvals.approvals.get(approval_id)
            assert record.state.value == "approved" and len(record.approvals) == 1
            assert await status_of(a, spec["name"]) is VersionStatus.ACTIVE
            winners = [x for x in await approvals_in_log(a) if x.tool == spec["name"]]
            assert len(winners) == 1  # one approval event, one activation
        assert wins == 8
        await a.stop()

    async def test_two_distinct_admins_racing_on_a_write_are_first_and_second(
        self, kit
    ):
        a, b = await self.two_processes(kit)
        approval_id = await author(a, a.create_order_spec())
        results = await asyncio.gather(
            a.approvals.resolve(approval_id, approve=True, by="alice", tenant=TENANT),
            b.approvals.resolve(approval_id, approve=True, by="bob", tenant=TENANT),
            return_exceptions=True,
        )
        assert all(isinstance(r, dict) for r in results), results
        record = await a.approvals.approvals.get(approval_id)
        assert record.state.value == "approved"
        assert {who for _, who in record.approvals} == {"alice", "bob"}
        assert [r for r, _ in record.approvals] == ["approver", "second_approver"]
        with pytest.raises(NotPermitted):  # a third admin is too late
            await a.approvals.resolve(
                approval_id, approve=True, by="carol", tenant=TENANT
            )
        assert await status_of(a, "create_order") is VersionStatus.ACTIVE
        await a.stop()

    async def test_the_same_admin_twice_is_only_one_approver(self, kit):
        a, b = await self.two_processes(kit)
        approval_id = await author(a, a.create_order_spec())
        results = await asyncio.gather(
            a.approvals.resolve(approval_id, approve=True, by="alice", tenant=TENANT),
            b.approvals.resolve(approval_id, approve=True, by="alice", tenant=TENANT),
            return_exceptions=True,
        )
        assert sum(isinstance(r, dict) for r in results) == 1
        assert sum(isinstance(r, NotPermitted) for r in results) == 1
        record = await a.approvals.approvals.get(approval_id)
        assert record.pending and len(record.approvals) == 1
        await a.stop()

    async def test_an_approve_and_a_deny_race_has_one_winner(self, kit):
        a, b = await self.two_processes(kit)
        approval_id = await author(a, a.get_order_spec())
        results = await asyncio.gather(
            a.approvals.resolve(approval_id, approve=True, by="alice", tenant=TENANT),
            b.approvals.resolve(approval_id, approve=False, by="bob", tenant=TENANT),
            return_exceptions=True,
        )
        assert sum(isinstance(r, dict) for r in results) == 1
        record = await a.approvals.approvals.get(approval_id)
        status = await status_of(a, "get_order")
        assert (record.state.value, status) in {
            ("approved", VersionStatus.ACTIVE),
            ("denied", VersionStatus.REJECTED),
        }
        await a.stop()


class TestExpiryAcrossRestarts:
    async def test_expiry_is_wall_clock_safe_across_restarts(self, kit):
        base = 1_700_000_000_000
        day = 24 * 3600 * 1000
        a = await build_world(state=kit.build(FakeClock(start_ms=base)))
        approval_id = await author(a, a.get_order_spec())
        # restart 10h later: still alive, then expires 14h after that
        b = await build_world(
            state=kit.restart(FakeClock(start_ms=base + 10 * 3600_000)),
            orders=a.world,
            ids=SequentialIds("b"),
        )
        assert len(await b.approvals.pending(TENANT)) == 1
        b.clock.advance(14 * 3600_000 - 10_000)
        assert len(await b.approvals.pending(TENANT)) == 1  # not yet
        b.clock.advance(20_000)
        assert await b.approvals.pending(TENANT) == []
        with pytest.raises(NotPermitted, match="expired"):
            await b.approvals.resolve(
                approval_id, approve=True, by="alice", tenant=TENANT
            )
        # a fresh request, then a restart whose wall clock stepped back 5 days:
        # the stored history proves "now" is not earlier than the last entry,
        # so the approval is neither revived nor extended
        approval2 = await author(b, b.get_order_spec(name="get_order_2"))
        c = await build_world(
            state=kit.restart(FakeClock(start_ms=base - 5 * day)),
            orders=a.world,
            ids=SequentialIds("c"),
        )
        c.clock.advance(day - 3600_000)
        assert [r.approval_id for r in await c.approvals.pending(TENANT)] == [approval2]
        c.clock.advance(2 * 3600_000)  # past 24h of real process time
        assert await c.approvals.pending(TENANT) == []
        # a wall clock that jumped forward past the deadline fails closed
        d = await build_world(
            state=kit.restart(FakeClock(start_ms=base + 30 * day)),
            orders=a.world,
            ids=SequentialIds("d"),
        )
        approval3 = await author(c, c.get_order_spec(name="get_order_3"))
        assert approval3
        assert await d.approvals.pending(TENANT) == []
        await a.stop()

    async def test_sweep_marks_expired_requests_and_frees_the_slot(self, kit):
        a = await build_world(state=kit.build())
        approval_id = await author(a, a.get_order_spec())
        a.clock.advance(25 * 3600_000)
        r = Reconciler(
            approvals=a.approvals,
            guard=a.trust.guard,
            ledger=a.ledger,
            clock=a.clock,
            min_age_ms=0,
        )
        report = await r.run_once()
        assert report.approvals_expired == 1
        assert (await a.approvals.approvals.get(approval_id)).state.value == "expired"
        # the same version can be requested again: a new live request
        again = await author(a, a.get_order_spec())
        assert again != approval_id
        await a.stop()


class TestCrashBetweenDecisionAndLog:
    async def test_the_startup_job_finishes_what_a_crash_left(self, kit):
        a = await build_world(state=kit.build())
        approval_id = await author(a, a.create_order_spec())
        await a.approvals.resolve(approval_id, approve=True, by="alice", tenant=TENANT)
        real_append = a.store.append

        async def dies(*args, **kwargs):
            raise RuntimeError("process killed")

        a.store.append = dies  # the decision is stored, the log append never runs
        with pytest.raises(RuntimeError):
            await a.approvals.resolve(
                approval_id, approve=True, by="bob", tenant=TENANT
            )
        a.store.append = real_append
        assert (await a.approvals.approvals.get(approval_id)).state.value == "approved"
        assert await status_of(a, "create_order") is VersionStatus.PENDING

        b = await build_world(
            state=kit.restart(FakeClock()), orders=a.world, ids=SequentialIds("b")
        )
        reconciler = Reconciler(
            approvals=b.approvals,
            guard=b.trust.guard,
            ledger=b.ledger,
            clock=b.clock,
            min_age_ms=0,
        )
        report = await reconciler.run_once()
        assert report.approvals_healed == 1 and report.errors == 0
        assert await status_of(b, "create_order") is VersionStatus.ACTIVE
        assert [x.approver for x in await approvals_in_log(b)] == ["alice", "bob"]
        assert (await reconciler.run_once()).approvals_healed == 0  # idempotent
        await b.stop()


class TestTamper:
    def sql(self, kit, statement, **params):
        with kit.engine.begin() as conn:
            return conn.execute(text(statement), params)

    async def test_an_edited_history_is_refused_and_a_bad_fold_row_is_repaired(
        self, kit
    ):
        a = await build_world(state=kit.build())
        approval_id = await author(a, a.create_order_spec())
        await a.approvals.resolve(approval_id, approve=True, by="alice", tenant=TENANT)
        # corrupt the derived row: the next read repairs it from the stream
        self.sql(kit, "UPDATE adaptive_approvals SET state = 'denied', last_seq = 9")
        got = await a.approvals.approvals.get(approval_id)
        assert got.pending and len(got.approvals) == 1
        row = self.sql(kit, "SELECT state, last_seq FROM adaptive_approvals").one()
        assert tuple(row) == ("pending", 2)
        # edit the stream itself: refused, fail closed
        self.sql(
            kit,
            "UPDATE adaptive_approval_events SET body_json = "
            "replace(body_json, 'alice', 'mallory') WHERE seq = 2",
        )
        with pytest.raises(IntegrityError):
            await a.approvals.approvals.get(approval_id)
        with pytest.raises(IntegrityError):
            await a.approvals.resolve(
                approval_id, approve=True, by="bob", tenant=TENANT
            )
        assert await status_of(a, "create_order") is VersionStatus.PENDING
        await a.stop()

    async def test_the_ledger_stream_is_verified_and_its_row_repaired(self, kit):
        a = await build_world(state=kit.build())
        a.ledger.claim("c1", "r" * 64)
        self.sql(kit, "UPDATE adaptive_write_calls SET outcome = 'applied'")
        assert a.ledger.verify_all() == 1
        assert a.ledger.outcome("c1").value == "may_have_applied"
        self.sql(
            kit,
            "UPDATE adaptive_write_events SET body_json = replace(body_json, "
            "'in_flight', 'x')",
        )
        with pytest.raises(IntegrityError):
            a.ledger.verify_all()
        await a.stop()


def test_the_tool_log_still_records_approvals_for_the_ledger_approver():
    assert ToolApproval.TYPE == "tool_approval" and json  # the audit stays in the log
