"""A fully wired trust layer over the mock orders system, for the trust tests.

``build_world`` returns the services (a real ``HostBroker`` speaking HTTP to
``OrdersWorld`` on loopback, the subprocess draft sandbox, in-memory store and
approvals, a canary credential held only by the broker) and helpers to author,
approve and call an external tool the way the agent does.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any, Optional

from adaptive_mock_orders import OrdersWorld

from control_plane.agent.adaptive.design import UI_MODES
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.executor import SandboxToolExecutor
from control_plane.agent.adaptive.services import AdaptiveServices
from control_plane.agent.adaptive.store import MemoryToolStore
from control_plane.agent.adaptive.system import DenyAllApprover
from control_plane.agent.adaptive.testing import (
    FakeClock,
    FakeDraftSandbox,
    FakeSandbox,
    SequentialIds,
)
from control_plane.agent.adaptive.trust.adapters import (
    MockIdp,
    MockOboExchanger,
    PlainHttpUpstream,
    StaticResolver,
    StaticSecrets,
    StoreAudit,
)
from control_plane.agent.adaptive.trust.approvals import (
    ApprovalService,
    InMemoryToolApprovalStore,
)
from control_plane.agent.adaptive.trust.broker import BrokerPolicy, HostBroker
from control_plane.agent.adaptive.trust.ports import CredentialSpec
from control_plane.agent.adaptive.trust.services import TrustServices
from control_plane.agent.adaptive.trust.writes import InMemoryOutcomeLedger, WriteGuard

CANARY = "tok-orders-secret-9f8e7d6c"  # the credential value: only the broker holds it
CREDENTIAL = "orders_api"

CREATE_ORDER_CODE = """\
import json


def run(args, ctx):
    reply = ctx['io'].request(
        'POST', '/orders',
        body={'client_ref': args['client_ref'], 'item': args['item'], 'qty': args['qty']},
    )
    outcome = reply.get('outcome')
    if outcome == 'applied':
        return {'context': 'order placed: ' + json.dumps(reply['body'], sort_keys=True)}
    if outcome == 'may_have_applied':
        return {'context': 'UNCONFIRMED: the order may or may not exist; do not retry'}
    return {'context': 'order not placed: ' + json.dumps(reply['body'], sort_keys=True)}
"""
ORDER_SCHEMA = {
    "type": "object",
    "properties": {
        "client_ref": {"type": "string"},
        "item": {"type": "string"},
        "qty": {"type": "integer"},
    },
    "required": ["client_ref", "item", "qty"],
}

GET_ORDER_CODE = """\
import json


def run(args, ctx):
    reply = ctx['io'].request('GET', '/orders/' + args['order_id'])
    return {'context': json.dumps([reply['status'], reply['body']], sort_keys=True)}
"""
GET_SCHEMA = {
    "type": "object",
    "properties": {"order_id": {"type": "string"}},
    "required": ["order_id"],
}


@dataclasses.dataclass
class TrustWorld:
    world: OrdersWorld
    services: AdaptiveServices
    trust: TrustServices
    store: MemoryToolStore
    clock: FakeClock
    ids: SequentialIds
    secrets: StaticSecrets
    broker: HostBroker
    ledger: InMemoryOutcomeLedger
    idp: MockIdp
    approvals: ApprovalService
    sandbox: FakeSandbox

    @property
    def context(self) -> Any:
        return SimpleNamespace(tenant_id="tenant-a", user_id="user-1", run_id="run-1")

    @property
    def scope(self) -> Scope:
        return Scope("tenant-a", "user-1")

    def belt(self, run_id: str = "run-1"):
        ctx = SimpleNamespace(tenant_id="tenant-a", user_id="user-1", run_id=run_id)
        return self.services.toolbelt(ctx)

    async def stop(self) -> None:
        await self.world.stop()

    # ---------- what the agent sends ----------

    def create_order_spec(self, name: str = "create_order", **overrides: Any) -> dict:
        spec = {
            "op": "create",
            "name": name,
            "description": "Place an order in the orders system.",
            "args_schema": ORDER_SCHEMA,
            "code": CREATE_ORDER_CODE,
            "capabilities": ["io.mediated", "secrets.read", "write.external"],
            "io": {
                "hosts": [self.world.host],
                "credential": CREDENTIAL,
                "operations": [
                    {
                        "name": "create_order",
                        "method": "POST",
                        "path": "/orders",
                        "write": True,
                        "readback": {
                            "path": "/orders",
                            "query": {"idempotency_key": "{idempotency_key}"},
                            "contains": ["{body.client_ref}"],
                        },
                    }
                ],
                "fixtures": [
                    {
                        "method": "POST",
                        "path": "/orders",
                        "status": 201,
                        "body": {"id": "o-fixture", "client_ref": "ref-test"},
                    }
                ],
            },
            "tests": [
                {
                    "name": "places",
                    "args": {"client_ref": "ref-test", "item": "bolt", "qty": 2},
                    "expect": {"contains": "order placed"},
                }
            ],
        }
        spec.update(overrides)
        return spec

    def get_order_spec(self, name: str = "get_order") -> dict:
        return {
            "op": "create",
            "name": name,
            "description": "Read one order from the orders system.",
            "args_schema": GET_SCHEMA,
            "code": GET_ORDER_CODE,
            "capabilities": ["io.mediated", "secrets.read"],
            "io": {
                "hosts": [self.world.host],
                "credential": CREDENTIAL,
                "operations": [
                    {"name": "get_order", "method": "GET", "path": "/orders/{id}"}
                ],
                "fixtures": [
                    {"method": "GET", "path": "/orders/o-1", "body": {"id": "o-1"}}
                ],
            },
            "tests": [
                {
                    "name": "reads",
                    "args": {"order_id": "o-1"},
                    "expect": {"contains": "o-1"},
                }
            ],
        }

    async def author(self, spec: dict, run_id: str = "run-1") -> dict:
        belt = self.belt(run_id)
        return await belt.forge_tool.forge.handle(spec)

    async def approve(self, approval_id: str, *people: str) -> dict:
        result: dict = {}
        for person in people:
            result = await self.approvals.resolve(
                approval_id, approve=True, by=person, tenant="tenant-a"
            )
        return result

    async def call(self, name: str, args: dict, run_id: str = "run-1") -> dict:

        belt = self.belt(run_id)
        snapshot = await belt.snapshot()
        tool = next(t for t in snapshot.tools if t.name == name)
        reply = await tool.run(args)
        return {"context": reply["context"], "parsed": _maybe_json(reply["context"])}


def _maybe_json(text: str) -> Optional[Any]:
    import json

    try:
        return json.loads(text)
    except ValueError:
        return None


async def build_world(
    *,
    allow_private: bool = True,
    rate_per_minute: int = 600,
    burst: int = 50,
    resolver_table: Optional[dict] = None,
    draft: Any = None,
    audit_factory: Any = None,
    obo: bool = False,
    store: Any = None,
    clock: Optional[FakeClock] = None,
    state: Any = None,
    orders: Any = None,
    ids: Any = None,
) -> TrustWorld:
    """``state`` (a ``trust_state_support.State``) swaps in durable approvals
    and ledger over its tool store; ``orders`` reuses a running mock system (a
    "restart" keeps the outside world); ``store``/``clock`` override either."""
    world = orders or await OrdersWorld(CANARY).start()
    clock = clock or (state.wall if state else FakeClock())
    ids = ids or SequentialIds()
    if store is None:
        store = state.tools if state and state.tools is not None else None
    store = store if store is not None else MemoryToolStore(clock)
    secrets = StaticSecrets().add(
        CredentialSpec(
            CREDENTIAL,
            hosts=(world.host,),
            obo=obo,
            audience=world.host,
        ),
        "" if obo else CANARY,
    )
    idp = MockIdp(clock, ids)
    audit = audit_factory(store, ids) if audit_factory else StoreAudit(store, ids)
    policy = BrokerPolicy(
        allowed_hosts=frozenset({world.host}),
        allow_private=allow_private,
        rate_per_minute=rate_per_minute,
        burst=burst,
    )
    broker = HostBroker(
        secrets=secrets,
        upstream=PlainHttpUpstream(),
        resolver=StaticResolver(resolver_table or {"orders.mock.test": ("127.0.0.1",)}),
        audit=audit,
        clock=clock,
        policy=policy,
        obo=MockOboExchanger(idp) if obo else None,
    )
    ledger = state.ledger if state else InMemoryOutcomeLedger()
    guard = WriteGuard(broker=broker, ledger=ledger, audit=audit)
    approvals = ApprovalService(
        store=store,
        approvals=state.approvals if state else InMemoryToolApprovalStore(),
        clock=state.clock if state else clock,
        ids=ids,
    )
    trust = TrustServices(
        store=store,
        approvals=approvals,
        broker=broker,
        guard=guard,
        draft=draft or FakeDraftSandbox(),
        secrets=secrets,
        policy=policy,
        ledger=ledger,
        clock=clock,
        ids=ids,
    )
    sandbox = FakeSandbox()
    services = AdaptiveServices(
        store=store,
        executor=SandboxToolExecutor(sandbox, clock, ids),
        clock=clock,
        ids=ids,
        approver=DenyAllApprover(),
        trust=trust,
        ui_modes=UI_MODES,
    )
    return TrustWorld(
        world,
        services,
        trust,
        store,
        clock,
        ids,
        secrets,
        broker,
        ledger,
        idp,
        approvals,
        sandbox,
    )
