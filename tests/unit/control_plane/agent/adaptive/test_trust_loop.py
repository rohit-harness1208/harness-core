"""The whole story through the real loop with a SCRIPTED model (no LLM, no
internet): the agent authors an external tool; it waits; a person approves it by
hash; in a later turn the agent calls it; it runs in the draft sandbox, through
the broker, against the mock orders system, exactly once, with a lost response
read back. Run on the subprocess draft sandbox and, when Docker is there, on the
real container."""

import json
import shutil
import subprocess

import pytest
from adaptive_trust_world import CANARY, build_world
from langchain_core.messages import HumanMessage, SystemMessage

from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.agent.adaptive.trust.leaks import LeakScan
from control_plane.agent.context.builder import build_context
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.runtime.base import RunFinished, TurnTimer
from control_plane.connectors.sandbox.docker_draft import (
    DEFAULT_IMAGE,
    DockerDraftSandbox,
)
from control_plane.prompts.base import RenderedPrompt
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent


class Prompt:
    def message(self):
        return SystemMessage("Base prompt.")

    def for_model(self):
        return RenderedPrompt(text="Base prompt.", variant="test")


def make_context(run_id):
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
    return ctx


async def turn(agent, model, run_id):
    ctx = make_context(run_id)
    items = [item async for item in agent.run(model, [], Prompt(), ctx)]
    assert isinstance(items[-1], RunFinished)
    new = items[-1].messages[len(ctx.messages) :]
    replies = [m["data"]["content"] for m in new if m["type"] == "tool"]
    return [json.loads(r) if r.startswith("{") else r for r in replies]


def docker_ready():
    if shutil.which("docker") is None:
        return False
    try:
        return (
            subprocess.run(
                ["docker", "image", "inspect", DEFAULT_IMAGE],
                capture_output=True,
                timeout=20,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.fixture(
    params=[
        "subprocess",
        pytest.param(
            "docker", marks=pytest.mark.skipif(not docker_ready(), reason="no docker")
        ),
    ]
)
async def tw(request):
    draft = DockerDraftSandbox() if request.param == "docker" else None
    world = await build_world(draft=draft)
    yield world
    await world.stop()
    if request.param == "docker":
        out = subprocess.run(
            [
                "docker",
                "ps",
                "-aq",
                "--filter",
                "label=harness=1",
                "--filter",
                "name=harness-draft-",
            ],
            capture_output=True,
            text=True,
        )
        for cid in out.stdout.split():
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


async def test_author_wait_approve_run_and_survive_a_lost_response(tw):
    agent = AdaptiveAgent(services=tw.services)
    spec = tw.create_order_spec()

    # turn 1: the agent writes the tool; it is parked, the model is told so
    model = ScriptedModel(
        [
            call("tool", spec, "c1"),
            call(
                "create_order", {"client_ref": "early", "item": "bolt", "qty": 1}, "c1b"
            ),
            say("It is waiting for approval; I will use it once it is approved."),
        ]
    )
    replies = await turn(agent, model, "run-1")
    created = replies[0]
    assert created["ok"] and created["tool"]["status"] == "pending_approval"
    approval = created["approval"]
    assert "cannot approve" in created["note"]
    assert (
        replies[1]["ok"] is False
        if isinstance(replies[1], dict)
        else "unknown" in replies[1].lower()
    )
    assert tw.world.orders == [] and tw.world.requests == []

    # a person approves exactly this hash (two people: it is a write)
    await tw.approve(approval["id"], "alice", "bob")

    # turn 2: the tool is active; the agent uses it
    tw.world.lose_next_response = True  # the first answer is lost after it applied
    model = ScriptedModel(
        [
            call(
                "create_order",
                {"client_ref": "order-42", "item": "bolt", "qty": 7},
                "c2",
            ),
            say("Done."),
        ]
    )
    replies = await turn(agent, model, "run-2")
    assert "order placed" in replies[0] and "order-42" in replies[0]
    assert [o["client_ref"] for o in tw.world.orders] == ["order-42"]  # one effect
    assert (
        len([r for r in tw.world.requests if r.method == "POST"]) == 1
    )  # never re-sent
    assert any(
        r.method == "GET" and r.query.get("idempotency_key") for r in tw.world.requests
    )
    # the tool was bound to the model only in turn 2
    assert "create_order" not in model.binds[0][:1]
    assert "create_order" in model.binds[0]

    # no secret anywhere: events, tool code, what the model saw
    scan = LeakScan([CANARY])
    await scan.log(tw.store, tw.scope)
    await scan.tool_code(tw.store, tw.scope)
    for messages in model.calls:
        scan.text("model request", json.dumps([str(m.content) for m in messages]))
    scan.value("replies", replies)
    assert scan.scanned_chars > 3000
    scan.assert_clean()
    assert tw.world.requests[0].auth_header == f"Bearer {CANARY}"
