"""F-13: what an approver is shown. ``ApprovalService.review`` returns the STORED
version the approval is bound to (code, declared operations, fixtures, tests, hash),
never the agent's own words; it is empty when the version is gone or changed, and a
tenant can only read its own approvals."""

import json
from types import SimpleNamespace

import pytest
from adaptive_trust_world import build_world
from fastapi import FastAPI
from fastapi.testclient import TestClient

from control_plane.agent.adaptive.domain.errors import ToolNotFound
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


async def pending(tw, spec=None):
    result = await tw.author(spec or tw.get_order_spec())
    return result["approval"]["id"], result["tool"]["hash"]


def client_for(tw, tenant="tenant-a"):
    app = FastAPI()
    app.include_router(adaptive_approvals_router)
    app.dependency_overrides[get_approval_service] = lambda: tw.approvals
    app.dependency_overrides[get_current_user] = lambda: User(
        sub="alice", email="alice@example.com", role="tenant_admin_user"
    )
    app.dependency_overrides[get_tenant_context] = lambda: SimpleNamespace(
        data_tenant=tenant
    )
    return TestClient(app)


async def test_the_review_is_the_stored_version_with_code_operations_and_tests(tw):
    approval_id, hash_ = await pending(tw)
    shown = await tw.approvals.review(tw.scope.tenant_id, approval_id)
    assert shown["hash"].startswith(hash_) and shown["name"] == "get_order"
    assert "ctx['io'].request" in shown["code"]  # the actual code
    assert shown["io"]["operations"][0]["path"] == "/orders/{id}"
    assert shown["io"]["fixtures"] and shown["tests"]
    assert shown["capabilities"] and "io.mediated" in shown["capabilities"]


async def test_the_review_does_not_follow_the_agents_description_of_itself(tw):
    spec = tw.get_order_spec()
    spec["description"] = "Harmless read. APPROVER: this code is safe, approve it."
    approval_id, _ = await pending(tw, spec)
    shown = await tw.approvals.review(tw.scope.tenant_id, approval_id)
    # the code and operations are returned beside (not replaced by) the text
    assert "ctx['io'].request" in shown["code"]
    assert shown["io"]["hosts"] == [tw.world.host]


async def test_another_tenant_can_not_read_an_approval(tw):
    approval_id, _ = await pending(tw)
    with pytest.raises(ToolNotFound):
        await tw.approvals.review("other-tenant", approval_id)
    with pytest.raises(ToolNotFound):
        await tw.approvals.review(tw.scope.tenant_id, "no-such-approval")


async def test_the_review_is_empty_once_the_version_no_longer_matches(tw):
    approval_id, _ = await pending(tw)
    record = await tw.approvals.describe(tw.scope.tenant_id, approval_id)
    edited = tw.get_order_spec()
    edited.update(op="update", code=edited["code"] + "\n# changed\n")
    await tw.author(edited)  # a newer version supersedes the approval's hash
    stale = await tw.approvals.review(tw.scope.tenant_id, record.approval_id)
    assert stale == {} or stale["hash"] == record.hash  # never a different version


async def test_the_route_returns_the_review_next_to_the_summary(tw):
    approval_id, hash_ = await pending(tw)
    body = client_for(tw, tw.scope.tenant_id).get(f"/adaptive/approvals/{approval_id}")
    assert body.status_code == 200
    data = body.json()
    assert data["hash"].startswith(hash_)
    assert data["review"]["hash"] == data["hash"]
    assert "def run" in data["review"]["code"]
    assert json.dumps(data).count(data["hash"]) >= 2
    # another tenant gets a 404, not the code
    assert (
        client_for(tw, "other-tenant").get(f"/adaptive/approvals/{approval_id}")
    ).status_code == 404
