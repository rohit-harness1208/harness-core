"""A real host process for the crash-injection test (run as a subprocess).

``python trust_crash_child.py DB_URL ORDERS_PORT MODE CRASH CALL_ID CLIENT_REF ABSENCE``

Builds the write path over a database (tool log, durable ledger, durable
approvals), a real ``HostBroker`` speaking HTTP to the parent's mock orders
system and a ``WriteGuard``. ``MODE`` is ``send`` (one write through the
guard) or ``reconcile`` (the startup job). ``CRASH`` names where the process
kills itself with SIGKILL, with no cleanup and no ``finally``:

- ``after_claim``   the in-flight record is stored, nothing was sent,
- ``after_send``    the upstream applied the write, the reply never got back,
- ``after_record``  the final outcome is in the ledger, the audit record is not,
- ``none``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import signal
import sys

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from store_support import sqlite_engine

from control_plane.agent.adaptive.domain.events import Actor
from control_plane.agent.adaptive.domain.io import IoOperation, Readback
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.ports import BrokerRequest, CallContext
from control_plane.agent.adaptive.store import DbToolStore
from control_plane.agent.adaptive.system import SystemClock, UuidIds
from control_plane.agent.adaptive.trust.adapters import (
    PlainHttpUpstream,
    StaticResolver,
    StaticSecrets,
    StoreAudit,
)
from control_plane.agent.adaptive.trust.approvals import ApprovalService
from control_plane.agent.adaptive.trust.broker import BrokerPolicy, HostBroker
from control_plane.agent.adaptive.trust.db import (
    DbOutcomeLedger,
    DbToolApprovalStore,
    DurableExpiryClock,
)
from control_plane.agent.adaptive.trust.ports import CredentialSpec
from control_plane.agent.adaptive.trust.reconcile import Reconciler
from control_plane.agent.adaptive.trust.writes import WriteGuard

TOKEN = "tok-orders-secret-9f8e7d6c"


def die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


async def main() -> None:
    url, port, mode, crash, call_id, client_ref, absence = sys.argv[1:8]
    if url.startswith("sqlite:///"):
        engine = sqlite_engine(url.removeprefix("sqlite:///"))
    else:
        engine = create_engine(url)
    sessions = sessionmaker(engine, autoflush=False)
    wall = SystemClock()
    stores: list = []
    clock = DurableExpiryClock(wall, lambda: max(s.high_water_ms() for s in stores))
    approvals = DbToolApprovalStore(clock, transaction=sessions.begin)
    ledger = DbOutcomeLedger(clock, transaction=sessions.begin)
    stores += [approvals, ledger]
    ids = UuidIds()
    tools = DbToolStore(wall, transaction=sessions.begin)
    host = f"orders.mock.test:{port}"
    secrets = StaticSecrets().add(CredentialSpec("orders_api", hosts=(host,)), TOKEN)
    audit = StoreAudit(tools, ids)
    broker = HostBroker(
        secrets=secrets,
        upstream=PlainHttpUpstream(),
        resolver=StaticResolver({"orders.mock.test": ("127.0.0.1",)}),
        audit=audit,
        clock=clock,
        policy=BrokerPolicy(
            allowed_hosts=frozenset({host}), allow_private=True, rate_per_minute=600
        ),
    )

    if crash == "after_claim":
        claim = ledger.claim

        def claim_then_die(*a, **k):
            result = claim(*a, **k)
            die()
            return result

        ledger.claim = claim_then_die
    elif crash == "after_send":
        call = broker.call

        async def call_then_die(request, ctx):
            reply = await call(request, ctx)
            if request.method == "POST":
                die()
            return reply

        broker.call = call_then_die
    elif crash == "after_record":
        record = ledger.record

        def record_then_die(call_id, rh, outcome, basis, *a, **k):
            record(call_id, rh, outcome, basis, *a, **k)
            if basis != "in_flight":
                die()

        ledger.record = record_then_die

    guard = WriteGuard(broker=broker, ledger=ledger, audit=audit)
    if mode == "reconcile":
        service = ApprovalService(
            store=tools, approvals=approvals, clock=clock, ids=ids
        )
        report = await Reconciler(
            approvals=service,
            guard=guard,
            ledger=ledger,
            clock=clock,
            min_age_ms=0,
        ).run_once()
        print(json.dumps(dataclasses.asdict(report)))
        return

    operation = IoOperation(
        "create_order",
        "POST",
        "/orders",
        write=True,
        readback=Readback(
            path="/orders",
            query={"idempotency_key": "{idempotency_key}"},
            contains=("{body.client_ref}",),
            absence_proves=absence == "1",
        ),
    )
    request = BrokerRequest(
        connector=host,
        method="POST",
        path="/orders",
        body={"client_ref": client_ref, "item": "bolt", "qty": 1},
        credential="orders_api",
        write=True,
        op="create_order",
    )
    ctx = CallContext(
        scope=Scope("tenant-a", "user-1"),
        call_id=call_id,
        tool="create_order",
        version_hash="v" * 64,
        principal="user-1",
        actor=Actor("adaptive", "run-1"),
        op_class="write",
    )
    reply = await guard.send(request, ctx, operation, {})
    print(json.dumps({"status": reply.status, "outcome": reply.outcome}))


if __name__ == "__main__":
    asyncio.run(main())
