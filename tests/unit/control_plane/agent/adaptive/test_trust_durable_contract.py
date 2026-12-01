"""The ``ToolApprovalStore`` and ``OutcomeLedger`` contracts, run against the
in-memory implementations, the database on SQLite and (``HARNESS_TEST_PG_URL``)
the database on Postgres: the same rules for all of them."""

import dataclasses

import pytest
from trust_state_support import BACKENDS, TrustKit

from control_plane.agent.adaptive.domain.approvals import (
    ApprovalRecord,
    ApprovalState,
)
from control_plane.agent.adaptive.domain.errors import ApprovalConflict, WriteBlocked
from control_plane.agent.adaptive.domain.writes import (
    PendingWrite,
    Verdict,
    WriteOutcome,
)


@pytest.fixture(params=BACKENDS)
def kit(request, tmp_path):
    kit = TrustKit(request.param, tmp_path)
    yield kit
    kit.dispose()


def record(approval_id="a1", *, roles=("approver",), tenant="t1", hash_="h" * 64, **kw):
    base = dict(
        approval_id=approval_id,
        tenant=tenant,
        author="author",
        tool="tool",
        version=1,
        hash=hash_,
        capabilities=("write.external",),
        hosts=("h.test",),
        credential="cred",
        roles=roles,
        expires_at_ms=10**12,
        created_ms=1,
    )
    base.update(kw)
    return ApprovalRecord(**base)


class TestApprovalStore:
    async def test_put_get_and_listing(self, kit):
        s = kit.build()
        r1, r2 = record("a1", created_ms=1), record("a2", hash_="g" * 64, created_ms=2)
        await s.approvals.put(r1)
        await s.approvals.put(r2)
        assert await s.approvals.get("a1") == r1
        assert await s.approvals.get("nope") is None
        assert await s.approvals.for_version("t1", "tool", "h" * 64) == [r1]
        assert await s.approvals.for_version("t2", "tool", "h" * 64) == []
        assert [r.approval_id for r in await s.approvals.pending("t1")] == ["a1", "a2"]
        assert await s.approvals.pending("t2") == []

    async def test_steps_and_terminal_states(self, kit):
        s = kit.build()
        two = record(roles=("approver", "second_approver"))
        await s.approvals.put(two)
        one = two.approve("alice", 0)
        await s.approvals.put(one, by="alice")
        assert (await s.approvals.get("a1")).approvals == (("approver", "alice"),)
        done = one.approve("bob", 0)
        await s.approvals.put(done, by="bob")
        got = await s.approvals.get("a1")
        assert got.state is ApprovalState.APPROVED
        assert await s.approvals.pending("t1") == []
        assert [r.approval_id for r in s.approvals.approved_all()] == ["a1"]

    async def test_single_use_a_settled_record_never_changes(self, kit):
        s = kit.build()
        r = record()
        await s.approvals.put(r)
        approved = r.approve("alice", 0)
        await s.approvals.put(approved, by="alice")
        with pytest.raises(ApprovalConflict):  # the same step again lost the race
            await s.approvals.put(approved, by="alice")
        with pytest.raises(ApprovalConflict):
            await s.approvals.put(r.deny("bob", 0), by="bob")
        with pytest.raises(ApprovalConflict):
            await s.approvals.put(r.cancel(), by="x")
        assert (await s.approvals.get("a1")).state is ApprovalState.APPROVED

    async def test_a_stale_base_is_refused(self, kit):
        """Two approvers read the same pending record; the second write is
        built on a base that is no longer the stored state."""
        s = kit.build()
        r = record(roles=("approver", "second_approver"))
        await s.approvals.put(r)
        await s.approvals.put(r.approve("alice", 0), by="alice")
        with pytest.raises(ApprovalConflict):
            await s.approvals.put(r.approve("bob", 0), by="bob")  # also "first"
        with pytest.raises(ApprovalConflict):
            await s.approvals.put(r.deny("bob", 0), by="bob")  # stale base too

    async def test_cancel_and_expire(self, kit):
        s = kit.build()
        a, b = record("a1"), record("a2", hash_="g" * 64)
        await s.approvals.put(a)
        await s.approvals.put(b)
        await s.approvals.put(a.cancel(), by="system")
        await s.approvals.put(b.expire(), by="system")
        assert (await s.approvals.get("a1")).state is ApprovalState.CANCELLED
        assert (await s.approvals.get("a2")).state is ApprovalState.EXPIRED
        assert await s.approvals.pending("t1") == []


RH = "r" * 64


def pending_write(call="c1", **kw):
    base = dict(
        tenant="t1",
        user="u1",
        tool="tool",
        version_hash="v" * 64,
        call_id=call,
        connector="h.test",
        credential="cred",
        idempotency_key="k" * 40,
        readback={"path": "/x", "contains": ["{body.f}"]},
        body_fields={"f": "1"},
    )
    base.update(kw)
    return PendingWrite(**base)


class TestOutcomeLedger:
    def test_claim_blocks_identical_writes_until_settled(self, kit):
        led = kit.build().ledger
        assert led.claim("c1", RH, pending_write("c1")) is None
        assert led.outcome("c1") is WriteOutcome.MAY_HAVE_APPLIED
        assert led.blocking(RH) == "c1"
        assert led.claim("c2", RH) == "c1"  # an identical write is blocked
        assert led.claim("c1", RH) == "c1"  # the same call again: never re-sent
        assert led.claim("c3", "s" * 64) is None  # another request is free
        led.settle("c1", Verdict(WriteOutcome.NOT_APPLIED, "proved"), "readback")
        assert led.blocking(RH) is None
        assert led.claim("c2", RH) is None

    @pytest.mark.parametrize(
        "outcome,blocks",
        [
            (WriteOutcome.ACCEPTED, True),
            (WriteOutcome.MAY_HAVE_APPLIED, True),
            (WriteOutcome.APPLIED, False),
            (WriteOutcome.NOT_APPLIED, False),
            (WriteOutcome.NOT_SENT, False),
        ],
    )
    def test_which_outcomes_block(self, kit, outcome, blocks):
        led = kit.build().ledger
        led.record("c1", RH, outcome, "broker")
        assert (led.blocking(RH) == "c1") is blocks

    def test_a_final_outcome_never_changes(self, kit):
        led = kit.build().ledger
        led.claim("c1", RH, pending_write())
        led.settle("c1", Verdict(WriteOutcome.APPLIED, "found"), "readback")
        led.settle("c1", Verdict(WriteOutcome.NOT_APPLIED, "late"), "reconcile")
        led.record("c1", RH, WriteOutcome.MAY_HAVE_APPLIED, "in_flight")
        assert led.outcome("c1") is WriteOutcome.APPLIED
        assert led.blocking(RH) is None

    def test_accepted_is_settled_later(self, kit):
        led = kit.build().ledger
        led.claim("c1", RH, pending_write())
        led.record("c1", RH, WriteOutcome.ACCEPTED, "broker", "http 202")
        assert led.blocking(RH) == "c1"
        led.settle("c1", Verdict(WriteOutcome.APPLIED, "found"), "readback")
        assert led.outcome("c1") is WriteOutcome.APPLIED

    def test_unsettled_lists_what_reconciliation_needs(self, kit):
        led = kit.build().ledger
        led.claim("c1", RH, pending_write("c1"))
        led.claim("c2", "s" * 64, pending_write("c2"))
        led.settle("c2", Verdict(WriteOutcome.APPLIED, "x"), "broker")
        listed = led.unsettled()
        assert [u.call_id for u in listed] == ["c1"]
        assert listed[0].pending.readback["path"] == "/x"
        assert listed[0].pending.body_fields == {"f": "1"}

    def test_settling_an_unknown_call_is_a_key_error(self, kit):
        with pytest.raises(KeyError):
            kit.build().ledger.settle("nope", Verdict(WriteOutcome.APPLIED), "x")

    def test_unknown_call_has_no_outcome(self, kit):
        assert kit.build().ledger.outcome("nope") is None


class TestDurability:
    """Only the database kinds: what a second process sees."""

    async def test_approvals_and_the_ledger_survive_a_restart(self, kit):
        if not kit.persistent:
            pytest.skip("memory does not survive a restart")
        first = kit.build()
        r = record(roles=("approver", "second_approver"))
        await first.approvals.put(r)
        await first.approvals.put(r.approve("alice", 0), by="alice")
        first.ledger.claim("c1", RH, pending_write())
        second = kit.restart()
        got = await second.approvals.get("a1")
        assert got.approvals == (("approver", "alice"),) and got.pending
        assert second.ledger.blocking(RH) == "c1"
        assert second.ledger.unsettled()[0].pending.call_id == "c1"

    async def test_one_unsettled_write_per_request_is_a_database_rule(self, kit):
        if not kit.persistent:
            pytest.skip("db only")
        led = kit.build().ledger
        led.claim("c1", RH)
        with pytest.raises(WriteBlocked):
            led.record("c2", RH, WriteOutcome.MAY_HAVE_APPLIED, "in_flight")

    async def test_one_live_request_per_version_and_author(self, kit):
        if not kit.persistent:
            pytest.skip("db only")
        s = kit.build()
        await s.approvals.put(record("a1"))
        with pytest.raises(ApprovalConflict):
            await s.approvals.put(dataclasses.replace(record("a2")))
        await s.approvals.put(record("a3", author="other"))
