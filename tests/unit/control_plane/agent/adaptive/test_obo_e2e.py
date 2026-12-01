"""The agent (SCRIPTED model, no LLM) calls an external tool through the broker
under the rep's delegated token, against the orders mock that verifies tokens
like a real system. Upstream tokens never leave the broker; revoking the rep's
grant mid-run kills the next call and pauses routines."""

import json

import pytest
from adaptive_trust_world import CREDENTIAL, TrustWorld
from langchain_core.messages import HumanMessage, SystemMessage
from obo_world import AUDIENCE, SECRET, build_harness

from control_plane.agent.adaptive.executor import SandboxToolExecutor
from control_plane.agent.adaptive.services import AdaptiveServices
from control_plane.agent.adaptive.store import MemoryToolStore
from control_plane.agent.adaptive.system import DenyAllApprover
from control_plane.agent.adaptive.testing import (
    FakeClock,
    FakeDraftSandbox,
    FakeSandbox,
    ScriptedModel,
    call,
    say,
)
from control_plane.agent.adaptive.trust.approvals import (
    ApprovalService,
    InMemoryToolApprovalStore,
)
from control_plane.agent.adaptive.trust.leaks import LeakScan
from control_plane.agent.adaptive.trust.obo.types import GrantState
from control_plane.agent.adaptive.trust.services import TrustServices
from control_plane.agent.adaptive.trust.writes import (
    InMemoryOutcomeLedger,
    WriteGuard,
)
from control_plane.agent.context.builder import build_context
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.runtime.base import RunFinished, TurnTimer
from control_plane.prompts.base import RenderedPrompt
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent


class Prompt:
    def message(self):
        return SystemMessage("Base prompt.")

    def for_model(self):
        return RenderedPrompt(text="Base prompt.", variant="test")


async def turn(agent, model, run_id):
    ctx = build_context(
        RunRequest(
            message=None,
            tenant_id="tenant-a",
            user_id="user-1",
            session_id="s1",
            run_id=run_id,
            provider_user_id="rep-1",
        )
    )
    ctx.messages = [HumanMessage("do it", id="h1")]
    ctx.timer = TurnTimer(ctx)
    items = [item async for item in agent.run(model, [], Prompt(), ctx)]
    assert isinstance(items[-1], RunFinished)
    new = items[-1].messages[len(ctx.messages) :]
    replies = [m["data"]["content"] for m in new if m["type"] == "tool"]
    return [json.loads(r) if r.startswith("{") else r for r in replies]


@pytest.fixture
async def tw():
    clock = FakeClock()
    store = MemoryToolStore(clock)
    h = await build_harness(
        dpop=True,
        resource_cls="orders",
        credential=CREDENTIAL,
        store=store,
        clock=clock,
    )
    ids = h.broker.ids
    ledger = InMemoryOutcomeLedger()
    guard = WriteGuard(broker=h.host_broker, ledger=ledger, audit=h.audit)
    approvals = ApprovalService(
        store=store, approvals=InMemoryToolApprovalStore(), clock=clock, ids=ids
    )
    trust = TrustServices(
        store=store,
        approvals=approvals,
        broker=h.host_broker,
        guard=guard,
        draft=FakeDraftSandbox(),
        secrets=h.secrets,
        policy=h.host_broker.policy,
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
    )
    world = TrustWorld(
        h.resource,
        services,
        trust,
        store,
        clock,
        ids,
        h.secrets,
        h.host_broker,
        ledger,
        h.env.idp,
        approvals,
        sandbox,
    )
    yield world, h
    await h.stop()


def tool_specs(world):
    return world.create_order_spec(), world.get_order_spec()


async def activate(world, spec, people=("alice", "bob")):
    result = await world.author(spec)
    assert result["ok"], result
    await world.approve(result["approval"]["id"], *people)


async def test_the_agent_acts_as_the_rep_and_no_token_leaves_the_broker(tw):
    world, h = tw
    grant = await h.consent()
    create, get = tool_specs(world)
    await activate(world, create)
    await activate(world, get, people=("alice",))
    agent = AdaptiveAgent(services=world.services)
    model = ScriptedModel(
        [
            call(
                "create_order", {"client_ref": "o-42", "item": "bolt", "qty": 7}, "c1"
            ),
            call("get_order", {"order_id": "o-1"}, "c2"),
            say("Done."),
        ]
    )
    replies = await turn(agent, model, "run-2")
    assert "order placed" in replies[0] and "o-42" in replies[0]
    assert [o["client_ref"] for o in h.resource.orders] == ["o-42"]  # one effect

    # the system saw the REP (sub) acting through the agent (act), per call
    posts = [
        (r, c)
        for r, c in zip(h.resource.requests, h.resource.claims)
        if r.method == "POST"
    ]
    assert len(posts) == 1 and posts[0][0].authorized
    claims = posts[0][1]
    assert claims["sub"] == "user-1" and claims["act"]["sub"] == "adaptive"
    assert claims["aud"] == AUDIENCE and claims["resource"] == f"http://{h.connector}"
    assert claims["authorization_details"][0]["payload_hash"]
    assert all(c is not None for c in h.resource.claims)  # reads were delegated too

    # tokens, refresh/subject tokens and the client secret appear nowhere the
    # model, a tool, a person or a log could see (not vacuous: the resource got them)
    record = h.broker.custody.get(grant.id, h.principal)
    canaries = [*h.broker.minted, record.refresh_token, record.subject_token, SECRET]
    assert json.dumps(h.resource.raw).count(h.broker.minted[0]) >= 1
    scan = LeakScan(canaries)
    await scan.log(world.store, world.scope)
    await scan.tool_code(world.store, world.scope)
    for messages in model.calls:
        scan.text("model request", json.dumps([str(m.content) for m in messages]))
    scan.value("replies", replies)
    scan.value("obo audit", h.obo_audit.records)
    assert scan.scanned_chars > 3000
    scan.assert_clean()


async def test_revoking_the_reps_grant_mid_run_kills_the_next_call_and_pauses_routines(
    tw,
):
    world, h = tw
    grant = await h.consent()
    h.broker.routines.bind(grant.id, "nightly-orders")
    create, _ = tool_specs(world)
    await activate(world, create)

    def rep_disconnects_the_app(messages):
        h.broker.on_revocation_signal(grant.id, "rep disconnected the app")
        return call(
            "create_order", {"client_ref": "second", "item": "nut", "qty": 1}, "c2"
        )

    model = ScriptedModel(
        [
            call(
                "create_order", {"client_ref": "first", "item": "bolt", "qty": 1}, "c1"
            ),
            rep_disconnects_the_app,
            say("Stopped."),
        ]
    )
    replies = await turn(AdaptiveAgent(services=world.services), model, "run-3")
    assert "order placed" in replies[0]
    assert "revoked" in json.dumps(replies[1]) or "not placed" in json.dumps(replies[1])
    assert [o["client_ref"] for o in h.resource.orders] == ["first"]  # never "second"
    posts = [r for r in h.resource.requests if r.method == "POST"]
    assert len(posts) == 1  # the second call never left the broker
    assert grant.state is GrantState.REVOKED
    assert h.broker.routines.paused == {"nightly-orders": "revoked"}
    # and nothing falls back to another identity
    assert all(c is None or c["sub"] == "user-1" for c in h.resource.claims)
