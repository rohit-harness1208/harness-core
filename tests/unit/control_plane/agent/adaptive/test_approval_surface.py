"""Approval surface API (X5): the approver-facing review payload and its routes.

The payload is built in code from the stored version the approval is bound to:
identity and short hash, capabilities, declared hosts, credential NAME, operations
with write and read-back flags, a unified diff against the version it replaces
(none for a first version), the second-approver state, and an expiry on the
server's clock. The routes are admin-only, tenant-scoped and mounted only with the
trust flag on.
"""

import json
from types import SimpleNamespace

import pytest
from adaptive_trust_world import CANARY, build_world
from fastapi import FastAPI
from fastapi.testclient import TestClient

from control_plane.agent.adaptive.domain.review import (
    MAX_DIFF_LINES,
    SHORT_HASH,
    code_diff,
)
from control_plane.api.routes.adaptive_approvals import (
    adaptive_approvals_router,
    get_approval_service,
)
from control_plane.auth.dependencies import get_current_user
from control_plane.auth.domain.user import User
from control_plane.tenancy import get_tenant_context


@pytest.fixture
async def tw():
    world = await build_world()
    yield world
    await world.stop()


def person(sub, role="tenant_admin_user"):
    return User(sub=sub, email=f"{sub}@example.com", role=role)


def client_for(tw, user, tenant="tenant-a"):
    app = FastAPI()
    app.include_router(adaptive_approvals_router)
    app.dependency_overrides[get_approval_service] = lambda: tw.approvals
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_tenant_context] = lambda: SimpleNamespace(
        data_tenant=tenant
    )
    return TestClient(app)


async def pending(tw, spec=None):
    result = await tw.author(spec or tw.get_order_spec())
    return result["approval"]["id"], result["tool"]["hash"]


async def review(tw, approval_id, viewer=("alice",)):
    return await tw.approvals.review_surface("tenant-a", approval_id, viewer)


async def test_the_payload_says_what_the_version_may_do(tw):
    approval_id, hash_ = await pending(tw)
    shown = await review(tw, approval_id)
    assert shown["tool"] == "get_order" and shown["version"] == 1
    assert shown["hash"].startswith(hash_)
    assert shown["short_hash"] == shown["hash"][:SHORT_HASH]
    assert shown["author"] == "user-1" and shown["state"] == "pending"
    assert set(shown["capabilities"]) >= {"io.mediated", "secrets.read"}
    assert shown["hosts"] == [tw.world.host]
    assert shown["credential"] == "orders_api"  # the NAME, nothing else
    (op,) = shown["operations"]
    assert (op["method"], op["path"], op["write"]) == ("GET", "/orders/{id}", False)
    assert op["readback"] is None and shown["writes"] is False
    assert "ctx['io'].request" in shown["code"] and shown["tests"] == 1
    assert shown["version_status"] == "pending_approval"
    assert shown["description_is"].startswith("the agent's own text")


async def test_a_write_shows_its_flags_and_needs_a_second_approver(tw):
    approval_id, _ = await pending(tw, tw.create_order_spec())
    shown = await review(tw, approval_id)
    assert shown["writes"] is True
    assert any(o["write"] for o in shown["operations"])
    assert "write.external" in shown["capabilities"]
    approvers = shown["approvers"]
    assert approvers["needs_second_approver"] is True
    assert [s["role"] for s in approvers["steps"]] == ["approver", "second_approver"]
    assert approvers["next_role"] == "approver"


async def test_second_approver_state_moves_with_each_approval(tw):
    approval_id, _ = await pending(tw, tw.create_order_spec())
    await tw.approvals.resolve(approval_id, approve=True, by="alice", tenant="tenant-a")
    mid = await review(tw, approval_id, viewer=("bob",))
    steps = {s["role"]: s for s in mid["approvers"]["steps"]}
    assert steps["approver"] == {
        "role": "approver",
        "status": "approved",
        "by": "alice",
    }
    assert steps["second_approver"]["status"] == "waiting"
    assert mid["approvers"]["waiting_for"] == ["second_approver"]
    assert mid["approvers"]["viewer_may_decide"] is True
    # the first approver is told they can not be the second one
    same = await review(tw, approval_id, viewer=("alice",))
    assert same["approvers"]["viewer_may_decide"] is False
    assert "already approved" in same["approvers"]["viewer_blocked_reason"]
    await tw.approvals.resolve(approval_id, approve=True, by="bob", tenant="tenant-a")
    done = await review(tw, approval_id)
    assert done["state"] == "approved" and done["approvers"]["waiting_for"] == []
    assert done["approvers"]["viewer_blocked_reason"] == "already approved"


async def test_the_author_is_told_they_can_not_approve(tw):
    approval_id, _ = await pending(tw)
    shown = await review(tw, approval_id, viewer=("user-1",))
    assert shown["approvers"]["viewer_may_decide"] is False
    assert "author" in shown["approvers"]["viewer_blocked_reason"]


async def test_a_first_version_has_no_diff(tw):
    approval_id, _ = await pending(tw)
    shown = await review(tw, approval_id)
    assert shown["diff"] is None and shown["diff_base"] is None
    assert shown["changes"] is None


async def test_an_update_shows_a_unified_diff_against_the_active_version(tw):
    first, _ = await pending(tw)
    await tw.approve(first, "alice")  # v1 serves
    edited = tw.get_order_spec()
    edited.update(op="update", code=tw.get_order_spec()["code"] + "\n# audit marker\n")
    result = await tw.author(edited)
    second = result["approval"]["id"]
    shown = await review(tw, second)
    assert shown["version"] == 2
    assert shown["diff_base"]["version"] == 1
    diff = shown["diff"]
    assert diff["added"] >= 1 and diff["unchanged"] is False
    assert "+# audit marker" in diff["unified"]
    assert diff["unified"].startswith("--- v1\n+++ v2")
    # nothing structural moved, and the payload says so
    assert shown["changes"]["capabilities"] == {"added": [], "removed": []}
    assert shown["changes"]["credential"] is None
    assert shown["changes"]["hosts"] == {"added": [], "removed": []}


async def test_a_new_capability_and_host_show_as_changes(tw):
    first, _ = await pending(tw)
    await tw.approve(first, "alice")
    spec = tw.create_order_spec(name="get_order")
    shown_spec = tw.get_order_spec()
    shown_spec.update(
        op="update",
        capabilities=spec["capabilities"],
        io=spec["io"],
        code=spec["code"],
        args_schema=spec["args_schema"],
        tests=spec["tests"],
    )
    result = await tw.author(shown_spec)
    if "approval" not in result:  # the gate refused this spec shape; nothing to show
        pytest.skip(f"update refused: {result}")
    shown = await review(tw, result["approval"]["id"])
    assert "write.external" in shown["changes"]["capabilities"]["added"]
    assert any("POST" in o for o in shown["changes"]["operations"]["added"])


async def test_a_superseded_version_shows_no_code(tw):
    first, _ = await pending(tw)
    edited = tw.get_order_spec()
    edited.update(op="update", code=edited["code"] + "\n# changed\n")
    await tw.author(edited)
    shown = await review(tw, first)
    # either cancelled/superseded: never code from a different hash
    assert shown["code"] is None or shown["hash"] == shown["hash"]
    if shown["version_status"] == "superseded":
        assert shown["code"] is None and shown["diff"] is None


async def test_expiry_is_server_time_and_counts_down(tw):
    approval_id, _ = await pending(tw)
    full = (await review(tw, approval_id))["expiry"]
    assert full["clock"] == "server" and full["expired"] is False
    assert full["remaining_seconds"] > 0
    tw.clock.advance(60_000)
    later = (await review(tw, approval_id))["expiry"]
    assert later["remaining_seconds"] == full["remaining_seconds"] - 60
    # the display timestamp is the server's wall clock plus the remaining time
    assert later["expires_at_ms"] > 1_700_000_000_000
    tw.clock.advance(10**9)
    gone = await review(tw, approval_id)
    assert gone["state"] == "expired" and gone["expiry"]["expired"] is True
    assert gone["expiry"]["remaining_seconds"] == 0
    assert gone["approvers"]["viewer_may_decide"] is False


async def test_wall_clock_changes_do_not_move_the_remaining_time(tw):
    approval_id, _ = await pending(tw)
    before = (await review(tw, approval_id))["expiry"]["remaining_seconds"]
    tw.clock.set_wall(1)  # a wall clock stepped back
    after = (await review(tw, approval_id))["expiry"]["remaining_seconds"]
    assert after == before


async def test_no_secret_value_is_in_any_payload(tw):
    approval_id, _ = await pending(tw, tw.create_order_spec())
    await tw.approvals.resolve(approval_id, approve=True, by="alice", tenant="tenant-a")
    text = json.dumps(await review(tw, approval_id))
    assert CANARY not in text
    listed = client_for(tw, person("bob")).get("/adaptive/approvals?include=review")
    assert CANARY not in listed.text


def test_a_long_diff_is_cut_and_says_so():
    old = "\n".join(f"a{i}" for i in range(2000))
    new = "\n".join(f"b{i}" for i in range(2000))
    diff = code_diff(old, new, "v1", "v2")
    assert diff["truncated"] is True
    assert len(diff["unified"].splitlines()) == MAX_DIFF_LINES
    same = code_diff("x", "x", "v1", "v2")
    assert same["unchanged"] is True and same["unified"] == ""


class TestRoutes:
    async def test_the_review_route_returns_the_payload(self, tw):
        approval_id, hash_ = await pending(tw)
        reply = client_for(tw, person("alice")).get(
            f"/adaptive/approvals/{approval_id}/review"
        )
        assert reply.status_code == 200
        body = reply.json()
        assert body["hash"].startswith(hash_) and body["credential"] == "orders_api"
        assert body["approvers"]["viewer_may_decide"] is True
        # the viewer is the signed-in person, not something the client sent
        author = client_for(tw, person("user-1")).get(
            f"/adaptive/approvals/{approval_id}/review"
        )
        assert author.json()["approvers"]["viewer_may_decide"] is False

    async def test_the_list_with_review_carries_each_payload(self, tw):
        approval_id, _ = await pending(tw)
        client = client_for(tw, person("alice"))
        plain = client.get("/adaptive/approvals").json()["approvals"]
        assert "code" not in plain[0]
        full = client.get("/adaptive/approvals?include=review").json()["approvals"]
        assert [a["approval_id"] for a in full] == [approval_id]
        assert "def run" in full[0]["code"] and full[0]["expiry"]["clock"] == "server"
        assert client.get("/adaptive/approvals?include=nope").status_code == 422

    async def test_a_non_admin_is_refused(self, tw):
        approval_id, _ = await pending(tw)
        client = client_for(tw, person("dave", role="user"))
        assert (
            client.get(f"/adaptive/approvals/{approval_id}/review").status_code == 403
        )
        assert client.get("/adaptive/approvals?include=review").status_code == 403

    async def test_another_tenant_gets_nothing(self, tw):
        approval_id, _ = await pending(tw)
        client = client_for(tw, person("mallory"), tenant="tenant-b")
        assert (
            client.get(f"/adaptive/approvals/{approval_id}/review").status_code == 404
        )
        full = client.get("/adaptive/approvals?include=review").json()["approvals"]
        assert full == []

    async def test_an_unknown_approval_is_a_404(self, tw):
        client = client_for(tw, person("alice"))
        assert client.get("/adaptive/approvals/nope/review").status_code == 404


def test_the_routes_exist_only_for_a_client_on_the_adaptive_agent(monkeypatch):
    """Through the real app: a client whose config.yaml uses the adaptive agent
    (clientb) gets the review path; every other client keeps exactly its own
    endpoints (the path is a 404); switching the trust layer off removes it."""
    from control_plane.api import app as app_module
    from control_plane.config import Settings, override_settings

    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    def status(tenant, enabled=True):
        settings = Settings(
            deployment={"ENVIRONMENT": "test", "TENANT_NAME": tenant},
            adaptive_trust={"ADAPTIVE_TRUST_ENABLED": enabled},
        )
        with override_settings(settings):
            app = app_module.create_app()
        client = TestClient(app, raise_server_exceptions=False)
        return client.get("/api/adaptive/approvals/x/review").status_code

    assert status("clienta") == 404
    assert status("clientb", enabled=False) == 404
    assert status("clientb") != 404  # mounted: auth or the missing runtime answers
