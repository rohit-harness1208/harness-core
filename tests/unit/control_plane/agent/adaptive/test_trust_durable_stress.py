"""Stress: many racing writers against the shared database. Invariants, not
timings, are asserted (the numbers are printed with ``-s``)."""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_trust_durable_contract import pending_write, record
from trust_state_support import TrustKit

from control_plane.agent.adaptive.domain.approvals import ApprovalState
from control_plane.agent.adaptive.domain.errors import ApprovalConflict
from control_plane.agent.adaptive.domain.writes import Verdict, WriteOutcome


@pytest.fixture(params=["db_sqlite", "db_pg"])
def kit(request, tmp_path):
    kit = TrustKit(request.param, tmp_path)
    yield kit
    kit.dispose()


def test_one_unsettled_write_per_request_under_contention(kit):
    ledger = kit.build().ledger
    hashes = [f"{n:064d}" for n in range(10)]
    rounds, threads = 8, 24
    started = time.perf_counter()
    claims = 0
    with ThreadPoolExecutor(threads) as pool:
        for rnd in range(rounds):
            jobs = [
                (rh, f"call-{rnd}-{t}-{k}")
                for k, rh in enumerate(hashes)
                for t in range(threads // 4)
            ]
            results = list(
                pool.map(
                    lambda j: (j, ledger.claim(j[1], j[0], pending_write(j[1]))), jobs
                )
            )
            claims += len(results)
            for rh in hashes:
                winners = [
                    j[1] for j, blocker in results if j[0] == rh and blocker is None
                ]
                assert len(winners) == 1, (rnd, rh, winners)
                assert ledger.blocking(rh) == winners[0]
                ledger.settle(winners[0], Verdict(WriteOutcome.APPLIED, "ok"), "broker")
                assert ledger.blocking(rh) is None
    elapsed = time.perf_counter() - started
    print(
        f"\n[{kit.kind}] ledger: {claims} racing claims, {rounds * len(hashes)} "
        f"winners (exactly one per request per round), {claims / elapsed:.0f} claims/s"
    )
    assert ledger.unsettled() == []
    assert ledger.verify_all() == rounds * len(hashes)  # one stream per winner


async def test_exactly_one_of_many_approvers_wins_each_approval(kit):
    approvals = [kit.build().approvals for _ in range(4)]  # four "processes"
    count, admins = 40, 8
    for n in range(count):
        await approvals[0].put(record(f"a{n}", hash_=f"{n:064d}"))
    started = time.perf_counter()

    async def attempt(n, admin):
        base = record(f"a{n}", hash_=f"{n:064d}")
        try:
            await approvals[admin % 4].put(
                base.approve(f"admin{admin}", 0), by=f"admin{admin}"
            )
            return True
        except ApprovalConflict:
            return False

    results = await asyncio.gather(
        *[attempt(n, admin) for n in range(count) for admin in range(admins)]
    )
    elapsed = time.perf_counter() - started
    assert sum(results) == count  # exactly one winner per approval
    for n in range(count):
        stored = await approvals[0].get(f"a{n}")
        assert stored.state is ApprovalState.APPROVED and len(stored.approvals) == 1
    assert approvals[0].verify_all() == count
    print(
        f"\n[{kit.kind}] approvals: {count * admins} racing resolves on {count} "
        f"approvals, {sum(results)} winners, {len(results) / elapsed:.0f} puts/s"
    )
