"""Crash injection: a real host process is SIGKILLed between the steps of a
write, a second process starts over the same database, and the mock orders
system (the ground truth, hosted here) shows what really happened.

The claim under test: whatever step the process dies at, the write is sent at
most once, and an uncertain one is settled by read-back at startup, never by a
re-send."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from adaptive_mock_orders import OrdersWorld
from sqlalchemy import create_engine, text
from store_support import PG_URL, sqlite_engine
from trust_state_support import STORE_TABLES, TRUST_TABLES

from control_plane.database.base import Base

HERE = Path(__file__).parent
SRC = HERE.parents[4] / "src"
CHILD = HERE / "trust_crash_child.py"


@pytest.fixture(params=["sqlite", "pg"])
def db_url(request, tmp_path):
    tables = [*STORE_TABLES, *TRUST_TABLES]
    if request.param == "sqlite":
        path = tmp_path / "crash.db"
        engine = sqlite_engine(path)
        Base.metadata.create_all(engine, tables=tables)
        engine.dispose()
        return f"sqlite:///{path}"
    if not PG_URL:
        pytest.skip("HARNESS_TEST_PG_URL is not set")
    engine = create_engine(PG_URL)
    Base.metadata.create_all(engine, tables=tables)
    with engine.begin() as conn:
        for table in tables:
            conn.execute(text(f"TRUNCATE {table.name}"))
    engine.dispose()
    return PG_URL


@pytest.fixture
async def orders():
    world = await OrdersWorld().start()
    yield world
    await world.stop()


async def child(
    db_url, world, mode, *, crash="none", call="call-1", ref="ref-1", absence=False
):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(SRC), str(HERE)]),
    }
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        str(CHILD),
        db_url,
        str(world.port),
        mode,
        crash,
        call,
        ref,
        "1" if absence else "0",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        cwd=str(SRC),
    )
    out, err = await asyncio.wait_for(proc.communicate(), 60)
    return proc.returncode, out.decode().strip(), err.decode()


def posts(world):
    return [r for r in world.requests if r.method == "POST"]


KILLED = -9


class TestKilledAtEachStep:
    async def test_killed_after_the_claim_nothing_was_sent_and_nothing_is_resent(
        self, db_url, orders
    ):
        code, out, err = await child(db_url, orders, "send", crash="after_claim")
        assert code == KILLED, err
        assert posts(orders) == []
        # the restarted host re-delivers the same call: the ledger blocks it
        code, out, err = await child(db_url, orders, "send")
        assert code == 0, err
        assert json.loads(out)["outcome"] in ("not_sent", "may_have_applied")
        assert posts(orders) == []
        # nothing declared absence proves: the startup job leaves it for a person
        code, out, err = await child(db_url, orders, "reconcile")
        report = json.loads(out)
        assert code == 0 and report["writes_left_unsettled"] == 1, err
        assert posts(orders) == []

    async def test_killed_after_the_claim_with_a_conclusive_readback_it_is_sent_once_later(
        self, db_url, orders
    ):
        await child(db_url, orders, "send", crash="after_claim", absence=True)
        code, out, err = await child(db_url, orders, "reconcile")
        report = json.loads(out)
        assert report["writes_not_applied"] == 1 and report["errors"] == 0, err
        # now settled "not applied": a fresh call of the same write may go
        code, out, err = await child(db_url, orders, "send", call="call-2")
        assert code == 0 and json.loads(out)["outcome"] == "applied", err
        assert [o["client_ref"] for o in orders.orders] == ["ref-1"]
        assert len(posts(orders)) == 1

    async def test_killed_after_the_send_it_is_settled_by_readback_never_resent(
        self, db_url, orders
    ):
        code, out, err = await child(db_url, orders, "send", crash="after_send")
        assert code == KILLED, err
        assert len(posts(orders)) == 1 and len(orders.orders) == 1  # it did apply
        # the same call re-delivered after the crash: not sent again
        code, out, err = await child(db_url, orders, "send")
        assert code == 0, err
        assert len(posts(orders)) == 1
        # an identical new call is blocked while unsettled
        code, out, err = await child(db_url, orders, "send", call="call-2")
        assert code == 0 and json.loads(out)["outcome"] == "not_sent", err
        assert len(posts(orders)) == 1
        # the startup job finds the evidence and settles it applied
        code, out, err = await child(db_url, orders, "reconcile")
        report = json.loads(out)
        assert code == 0 and report["writes_applied"] == 1, err
        assert len(posts(orders)) == 1 and len(orders.orders) == 1
        reads = [r for r in orders.requests if r.method == "GET"]
        assert (
            reads
            and reads[-1].query["idempotency_key"] == posts(orders)[0].idempotency_key
        )
        # settled applied: re-delivery returns the recorded outcome, still no send
        code, out, err = await child(db_url, orders, "send")
        assert json.loads(out)["outcome"] == "applied"
        assert len(posts(orders)) == 1

    async def test_killed_after_the_record_the_outcome_is_kept_and_nothing_is_resent(
        self, db_url, orders
    ):
        code, out, err = await child(db_url, orders, "send", crash="after_record")
        assert code == KILLED, err
        assert len(posts(orders)) == 1
        code, out, err = await child(db_url, orders, "send")
        assert code == 0 and json.loads(out)["outcome"] == "applied", err
        assert len(posts(orders)) == 1

    async def test_hosts_racing_on_one_identical_write_while_the_first_is_unsettled_send_it_once(
        self, db_url, orders
    ):
        """Four host processes start the same write at once; the one that wins
        the claim is killed after sending, so the write stays unsettled, and the
        other three must be blocked by the shared ledger."""
        results = await asyncio.gather(
            *[
                child(
                    db_url,
                    orders,
                    "send",
                    crash="after_send",
                    call=f"call-{n}",
                    ref="same",
                )
                for n in range(4)
            ]
        )
        assert sorted(code for code, _, _ in results) == [KILLED, 0, 0, 0], [
            e for _, _, e in results
        ]
        outcomes = [json.loads(out)["outcome"] for code, out, _ in results if code == 0]
        assert outcomes == ["not_sent"] * 3
        assert len(posts(orders)) == 1 and len(orders.orders) == 1
