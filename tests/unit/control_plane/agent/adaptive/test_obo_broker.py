"""The OBO broker end to end against the local IdP and a protected resource that
verifies the delegated tokens: the rep's identity, resource binding, caching,
payload-bound writes, delegation, revocation and refresh handling."""

import asyncio

import pytest
from obo_world import (
    AUDIENCE,
    READ,
    SECRET,
    TENANT,
    USER,
    WRITE,
    build_harness,
)

from control_plane.agent.adaptive.domain.events import Actor
from control_plane.agent.adaptive.trust.obo.broker import (
    OboConnector,
)
from control_plane.agent.adaptive.trust.obo.types import (
    AttenuationError,
    AuthMode,
    GrantState,
    OboCall,
    OboError,
    OboPrincipal,
)


@pytest.fixture(params=["dpop", "bearer"])
async def h(request):
    harness = await build_harness(dpop=request.param == "dpop")
    yield harness
    await harness.stop()


class TestConsentAndRegistration:
    async def test_the_rep_consents_inside_the_admins_registration(self, h):
        grant = await h.consent()
        assert grant.state is GrantState.ACTIVE and grant.depth == 0
        record = h.broker.custody.get(grant.id, h.principal)
        assert record.refresh_token and record.subject_token
        assert h.broker.supports_routines(grant.id)

    async def test_without_an_admin_registration_there_is_no_grant(self, h):
        h.broker.registrations.clear()
        with pytest.raises(OboError) as caught:
            await h.consent()
        assert caught.value.code == "not_registered"

    @pytest.mark.parametrize(
        "over",
        [
            dict(scopes=frozenset({READ, WRITE, "orders.admin"})),
            dict(methods=frozenset({"GET", "POST", "DELETE"})),
            dict(budget=1000),
            dict(max_depth=5),
            dict(expires_at_ms=10**15),
            dict(hosts=frozenset({"*.example.com"})),
        ],
    )
    async def test_consent_can_only_narrow_never_widen_the_registration(self, h, over):
        with pytest.raises(OboError) as caught:
            await h.consent(limits=h.limits(**over))
        assert caught.value.code == "exceeds_registration"


class TestTheCall:
    async def test_the_call_carries_the_reps_delegated_token_and_the_agent(self, h):
        await h.consent()
        reply = await h.call("GET", "/records/1")
        assert reply.status == 200 and reply.body["sub"] == USER
        assert (
            reply.body["act"]["sub"] == "adaptive"
            and reply.body["act"]["run_id"] == "run-1"
        )
        assert reply.body["scope"] == READ  # attenuated for a read
        seen = h.resource.seen[-1]
        scheme = seen["headers"]["authorization"].split(" ")[0]
        assert scheme == ("DPoP" if h.env.adapter.dpop else "Bearer")
        assert seen["claims"]["aud"] == AUDIENCE
        assert seen["claims"]["resource"] == f"http://{h.connector}"

    async def test_reads_reuse_a_cached_token_writes_never_do(self, h):
        await h.consent()
        await h.call("GET", "/records/1")
        before = h.env.idp.token_requests
        await h.call("GET", "/records/2")
        assert h.env.idp.token_requests == before  # cached: no IdP round trip
        await h.call("POST", "/records", {"n": 1})
        await h.call("POST", "/records", {"n": 2})
        assert h.env.idp.token_requests == before + 2  # one exchange per write

    async def test_a_write_token_carries_the_payload_hash(self, h):
        await h.consent()
        await h.call("POST", "/records", {"n": 1})
        details = h.resource.seen[-1]["claims"]["authorization_details"][0]
        assert details["actions"] == ["POST"] and details["scopes"] == [WRITE]
        intent = [r for r in h.obo_audit.records if r.phase == "intent"][-1]
        assert details["payload_hash"] == intent.payload_hash

    async def test_audit_names_both_principals_and_never_a_token(self, h):
        grant = await h.consent()
        await h.call("POST", "/records", {"n": 1})
        phases = [(r.phase, r.outcome) for r in h.obo_audit.records]
        assert phases == [("intent", "allowed"), ("result", "applied")]
        record = h.obo_audit.records[0]
        assert (record.principal, record.actor, record.grant_id) == (
            USER,
            "adaptive",
            grant.id,
        )
        assert record.mode == "obo_exchange" and record.tenant == TENANT
        blob = repr(h.obo_audit.records)
        for token in h.broker.minted:
            assert token not in blob

    async def test_no_grant_means_no_call_and_no_service_fallback(self, h):
        reply = await h.call("GET", "/records/1")
        assert reply.error == "grant_unknown" and not reply.sent
        assert h.resource.seen == []

    async def test_another_rep_never_borrows_a_grant(self, h):
        await h.consent()
        reply = await h.call("GET", "/records/1", user="user-2")
        assert reply.error == "grant_unknown" and h.resource.seen == []

    async def test_a_method_or_host_outside_the_grant_is_refused(self, h):
        await h.consent(limits=h.limits(methods=frozenset({"GET"})))
        reply = await h.call("POST", "/records", {"n": 1})
        assert reply.error == "method_not_allowed" and h.resource.seen == []

    async def test_budget_is_enforced(self, h):
        await h.consent(limits=h.limits(budget=2))
        assert (await h.call("GET", "/a")).status == 200
        assert (await h.call("GET", "/b")).status == 200
        reply = await h.call("GET", "/c")
        assert reply.error == "budget_exhausted" and len(h.resource.seen) == 2

    async def test_audit_down_means_nothing_is_minted_or_sent(self, h):
        await h.consent()
        before = h.env.idp.token_requests
        h.obo_audit.fail = True
        reply = await h.call("GET", "/records/1")
        assert reply.error == "audit_unavailable" and not reply.sent
        assert h.env.idp.token_requests == before and h.resource.seen == []


class TestDelegation:
    async def test_a_worker_acts_under_its_own_narrower_grant(self, h):
        root = await h.consent()
        child = h.broker.mint_child(
            root.id,
            worker="worker-a",
            limits=h.child_limits(root, budget=2),
        )
        actor = Actor("adaptive", "run-1", ("worker-a",))
        reply = await h.call("GET", "/records/1", actor=actor)
        assert reply.status == 200
        assert reply.body["act"]["chain"] == ["adaptive", "worker-a"]
        assert (
            await h.call("POST", "/records", {"n": 1}, actor=actor)
        ).error == "method_not_allowed"
        assert root.used == 1 and child.used == 1  # charged up the chain

    async def test_a_worker_without_a_grant_gets_nothing_not_the_roots_authority(
        self, h
    ):
        await h.consent()
        reply = await h.call(
            "GET", "/records/1", actor=Actor("adaptive", "run-1", ("rogue",))
        )
        assert reply.error == "grant_unknown" and h.resource.seen == []

    async def test_a_widened_child_is_refused_at_minting(self, h):
        root = await h.consent()
        with pytest.raises(AttenuationError):
            h.broker.mint_child(
                root.id,
                worker="w",
                limits=h.child_limits(root, scopes=frozenset({READ, "orders.admin"})),
            )


class TestRevocation:
    async def test_revocation_mid_run_kills_the_next_call_and_pauses_routines(self, h):
        root = await h.consent()
        child = h.broker.mint_child(
            root.id,
            worker="worker-a",
            limits=h.child_limits(root),
        )
        h.broker.routines.bind(root.id, "weekly-digest")
        h.broker.routines.bind(child.id, "worker-poller")
        assert (await h.call("GET", "/records/1")).status == 200
        seen = len(h.resource.seen)
        idp_revoked, changes = await h.broker.revoke(root.id)
        assert idp_revoked  # the refresh token is dead at the IdP, not only here
        assert {c.grant_id for c in changes} == {root.id, child.id}
        reply = await h.call("GET", "/records/1")
        assert reply.error == "revoked" and not reply.sent
        assert (
            await h.call("GET", "/x", actor=Actor("adaptive", "r", ("worker-a",)))
        ).error == "revoked"
        assert len(h.resource.seen) == seen  # nothing left the broker
        assert h.broker.routines.paused == {
            "weekly-digest": "revoked",
            "worker-poller": "revoked",
        }
        assert not h.broker.custody.has(root.id)  # custody wiped
        assert not h.broker._cache  # cached upstream tokens dropped

    async def test_an_idp_side_withdrawal_ends_in_needs_reconsent_without_retry(
        self, h
    ):
        root = await h.consent()
        child = h.broker.mint_child(root.id, worker="w", limits=h.child_limits(root))
        h.broker.routines.bind(root.id, "digest")
        assert (await h.call("GET", "/records/1")).status == 200
        h.env.idp.revoke_user(TENANT, USER)
        h.clock.set_wall(h.clock.now_ms() + 400_000)  # tokens expire; renewal is needed
        reply = await h.call("GET", "/records/1")
        assert reply.error == "needs_reconsent" and not reply.sent
        assert root.state is GrantState.NEEDS_RECONSENT
        assert child.state is GrantState.NEEDS_RECONSENT  # the cascade
        assert h.broker.routines.paused["digest"] == "needs_reconsent"
        asked = h.env.idp.token_requests
        again = await h.call("GET", "/records/1")
        assert again.error == "needs_reconsent"
        assert h.env.idp.token_requests == asked  # never retried against the IdP

    async def test_reconsent_restores_the_root_but_not_children_or_routines(self, h):
        root = await h.consent()
        child = h.broker.mint_child(root.id, worker="w", limits=h.child_limits(root))
        h.broker.routines.bind(root.id, "digest")
        h.broker.set_state(root.id, GrantState.NEEDS_RECONSENT, "invalid_grant")
        code, verifier = h.env.code()
        token = await h.env.adapter.exchange_code(
            code=code, redirect_uri="https://app.local.test/cb", code_verifier=verifier
        )
        from control_plane.agent.adaptive.trust.obo.custody import CustodyRecord

        h.broker.reconsent(
            root.id,
            CustodyRecord(
                refresh_token=token.refresh_token,
                subject_token=token.access_token,
                subject_expires_ms=h.clock.now_ms() + 300_000,
            ),
        )
        assert (
            root.state is GrantState.ACTIVE
            and child.state is GrantState.NEEDS_RECONSENT
        )
        assert h.broker.routines.is_paused("digest")  # resumed explicitly, later
        assert (await h.call("GET", "/records/1")).status == 200

    async def test_a_revocation_signal_revokes_like_an_explicit_revoke(self, h):
        root = await h.consent()
        h.broker.on_revocation_signal(root.id, "app disconnected by the rep")
        assert (await h.call("GET", "/records/1")).error == "revoked"

    async def test_an_idp_outage_is_not_a_revocation(self, h):
        root = await h.consent()
        h.env.idp.fail_next = (503, "temporarily_unavailable")
        reply = await h.call("GET", "/records/1")
        assert reply.error == "upstream_error" and not reply.sent
        assert root.state is GrantState.ACTIVE
        assert (await h.call("GET", "/records/1")).status == 200  # and it recovers

    async def test_revoke_without_an_idp_endpoint_still_revokes_locally(self, h):
        root = await h.consent()
        h.env.adapter.revocation_endpoint = ""
        idp_revoked, _ = await h.broker.revoke(root.id)
        assert idp_revoked is False and root.state is GrantState.REVOKED


class TestRefreshHandling:
    async def test_parallel_calls_spend_a_rotating_refresh_token_once(self, h):
        root = await h.consent()
        h.clock.set_wall(h.clock.now_ms() + 400_000)  # subject token expired
        replies = await asyncio.gather(
            h.call("GET", "/a"), h.call("GET", "/b"), h.call("GET", "/c")
        )
        assert [r.status for r in replies] == [200, 200, 200]
        record = h.broker.custody.get(root.id, h.principal)
        assert record.rotations == 1  # not 3, and no reuse-triggered revocation
        assert root.state is GrantState.ACTIVE

    async def test_a_stale_cached_token_is_replaced_once_then_the_grant_is_flagged(
        self, h
    ):
        root = await h.consent()
        h.resource.force_401 = True  # the resource rejects whatever it is sent
        reply = await h.call("GET", "/records/1")
        assert reply.status == 401
        gets = [s for s in h.resource.seen if s["method"] == "GET"]
        assert len(gets) == 2  # exactly one retry with a fresh token
        assert root.state is GrantState.NEEDS_RECONSENT
        assert (await h.call("GET", "/records/1")).error == "needs_reconsent"


class TestUserOauthMode:
    async def test_refresh_with_resource_binding_for_a_user_oauth_connector(self, h):
        broker = h.broker
        broker.connectors[h.connector] = OboConnector(
            mode=AuthMode.USER_OAUTH,
            idp=h.env.adapter,
            audience={},
            read_scopes=(READ,),
            write_scopes=(WRITE,),
        )
        await h.consent()
        reply = await h.call("GET", "/records/1")
        assert (
            reply.status == 200
            and h.resource.seen[-1]["claims"]["resource"] == f"http://{h.connector}"
        )
        assert (
            "act" not in h.resource.seen[-1]["claims"]
        )  # a refresh-minted token, no delegation


async def test_the_dpop_nonce_demanded_by_a_resource_is_learned_and_retried():
    h = await build_harness(dpop=True, resource_nonce=True)
    try:
        await h.consent()
        reply = await h.call("POST", "/records", {"n": 1})
        assert reply.status == 200
        statuses = [s["status"] for s in h.resource.seen]
        assert statuses == [401, 200]  # the first attempt was not processed
        assert (await h.call("GET", "/records/1")).status == 200  # nonce remembered
        assert [s["status"] for s in h.resource.seen] == [401, 200, 200]
    finally:
        await h.stop()


async def test_the_idp_demanding_a_dpop_nonce_is_handled_in_the_call_path():
    h = await build_harness(dpop=True, idp_nonce=True, auth="secret")
    try:
        await h.consent()
        assert (await h.call("GET", "/records/1")).status == 200
    finally:
        await h.stop()


async def test_the_client_secret_never_reaches_the_resource_or_the_reply():
    h = await build_harness(dpop=False, auth="secret")
    try:
        await h.consent()
        reply = await h.call("GET", "/records/1")
        assert SECRET not in repr(reply) and SECRET not in repr(h.resource.seen)
        assert OboPrincipal(TENANT, USER) == h.principal
        assert OboCall("GET", "https://x.test/") is not None
    finally:
        await h.stop()
