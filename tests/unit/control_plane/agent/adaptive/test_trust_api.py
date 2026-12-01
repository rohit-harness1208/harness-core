"""The approvals route: a signed-in admin approves by hash; the agent and the
author can not; a mismatching hash, another tenant and a non-admin are refused."""

from types import SimpleNamespace

import pytest
from adaptive_trust_world import build_world
from fastapi import FastAPI
from fastapi.testclient import TestClient

from control_plane.api.routes.adaptive_approvals import (
    adaptive_approvals_router,
    get_approval_service,
)
from control_plane.auth.dependencies import get_current_user
from control_plane.auth.domain.user import User
from control_plane.tenancy import get_tenant_context

ADMIN = "tenant_admin_user"


def client_for(tw, user: User, tenant="tenant-a"):
    app = FastAPI()
    app.include_router(adaptive_approvals_router)
    app.dependency_overrides[get_approval_service] = lambda: tw.approvals
    app.dependency_overrides[get_current_user] = lambda: user
    app.dependency_overrides[get_tenant_context] = lambda: SimpleNamespace(
        data_tenant=tenant
    )
    return TestClient(app)


def person(sub, role=ADMIN, **kw):
    return User(sub=sub, email=f"{sub}@example.com", role=role, **kw)


@pytest.fixture
async def tw():
    world = await build_world()
    yield world
    await world.stop()


async def pending(tw, spec=None):
    result = await tw.author(spec or tw.get_order_spec())
    return result["approval"]["id"], result["tool"]["hash"]


class TestRoute:
    async def test_an_admin_lists_and_approves_by_hash_and_the_tool_goes_active(
        self, tw
    ):
        approval_id, hash_ = await pending(tw)
        client = client_for(tw, person("alice"))
        listed = client.get("/adaptive/approvals").json()["approvals"]
        assert [a["approval_id"] for a in listed] == [approval_id]
        assert listed[0]["credential"] == "orders_api" and listed[0]["needs"] == [
            "approver"
        ]
        done = client.post(
            f"/adaptive/approvals/{approval_id}/resolve",
            json={"decision": "approve", "hash": hash_},
        )
        assert done.status_code == 200 and done.json()["state"] == "approved"
        record = (await tw.store.load(tw.scope)).records["get_order"]
        assert record.active is not None

    async def test_a_hash_that_does_not_match_is_refused(self, tw):
        approval_id, _ = await pending(tw)
        client = client_for(tw, person("alice"))
        reply = client.post(
            f"/adaptive/approvals/{approval_id}/resolve",
            json={"decision": "approve", "hash": "0" * 16},
        )
        assert reply.status_code == 409
        assert (await tw.store.load(tw.scope)).records["get_order"].active is None

    async def test_the_agents_identities_and_the_author_are_refused(self, tw):
        approval_id, hash_ = await pending(tw)
        for user in (
            person("agent"),
            person("harness"),
            person("user-1"),  # the author
            person("someone", id="user-1"),  # the author under another id
        ):
            reply = client_for(tw, user).post(
                f"/adaptive/approvals/{approval_id}/resolve",
                json={"decision": "approve", "hash": hash_},
            )
            assert reply.status_code == 403, user
        assert (await tw.store.load(tw.scope)).records["get_order"].active is None

    async def test_a_non_admin_is_refused(self, tw):
        approval_id, hash_ = await pending(tw)
        client = client_for(tw, person("alice", role="regular_user"))
        assert client.get("/adaptive/approvals").status_code == 403
        reply = client.post(
            f"/adaptive/approvals/{approval_id}/resolve",
            json={"decision": "approve", "hash": hash_},
        )
        assert reply.status_code == 403

    async def test_another_tenant_sees_and_resolves_nothing(self, tw):
        approval_id, hash_ = await pending(tw)
        client = client_for(tw, person("mallory"), tenant="tenant-b")
        assert client.get("/adaptive/approvals").json()["approvals"] == []
        assert client.get(f"/adaptive/approvals/{approval_id}").status_code == 404
        reply = client.post(
            f"/adaptive/approvals/{approval_id}/resolve",
            json={"decision": "approve", "hash": hash_},
        )
        assert reply.status_code == 404

    async def test_a_write_needs_a_second_person_and_a_repeat_is_refused(self, tw):
        approval_id, hash_ = await pending(tw, tw.create_order_spec())
        body = {"decision": "approve", "hash": hash_}
        url = f"/adaptive/approvals/{approval_id}/resolve"
        first = client_for(tw, person("alice")).post(url, json=body)
        assert first.json()["state"] == "pending"
        assert client_for(tw, person("alice")).post(url, json=body).status_code == 403
        second = client_for(tw, person("bob")).post(url, json=body)
        assert second.json()["state"] == "approved"
        assert client_for(tw, person("carol")).post(url, json=body).status_code == 403

    async def test_a_denial_ends_it(self, tw):
        approval_id, hash_ = await pending(tw)
        client = client_for(tw, person("alice"))
        reply = client.post(
            f"/adaptive/approvals/{approval_id}/resolve",
            json={"decision": "deny", "hash": hash_, "reason": "not today"},
        )
        assert reply.json()["state"] == "denied"
        assert client.get("/adaptive/approvals").json()["approvals"] == []

    async def test_a_bad_body_is_a_422(self, tw):
        approval_id, _ = await pending(tw)
        client = client_for(tw, person("alice"))
        url = f"/adaptive/approvals/{approval_id}/resolve"
        assert (
            client.post(url, json={"decision": "maybe", "hash": "x" * 16}).status_code
            == 422
        )
        assert (
            client.post(url, json={"decision": "approve", "hash": "short"}).status_code
            == 422
        )

    def test_without_the_trust_layer_the_route_answers_404(self, monkeypatch):
        import control_plane.api.routes.adaptive_approvals as module

        monkeypatch.setattr(
            module,
            "current_kernel",
            lambda: SimpleNamespace(
                runtime=SimpleNamespace(services=SimpleNamespace(trust=None))
            ),
        )
        app = FastAPI()
        app.include_router(adaptive_approvals_router)
        app.dependency_overrides[get_current_user] = lambda: person("alice")
        app.dependency_overrides[get_tenant_context] = lambda: SimpleNamespace(
            data_tenant="tenant-a"
        )
        assert TestClient(app).get("/adaptive/approvals").status_code == 404
