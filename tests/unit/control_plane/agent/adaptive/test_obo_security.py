"""Security properties of the OBO layer: replay, audience, widening, expiry,
sender constraint, payload binding, clock skew and secrets in logs."""

import json
import logging

import pytest
from obo_world import READ, SECRET, WRITE, build_harness

from control_plane.agent.adaptive.trust.leaks import LeakScan
from control_plane.agent.adaptive.trust.obo.capability import CapabilityHolder
from control_plane.agent.adaptive.trust.obo.dpop import DpopSigner
from control_plane.agent.adaptive.trust.obo.local_idp import ResourceVerifier
from control_plane.agent.adaptive.trust.obo.types import (
    AttenuationError,
    GrantState,
    OboCall,
    OboError,
    OboPrincipal,
)


@pytest.fixture
async def h():
    harness = await build_harness(dpop=True)
    yield harness
    await harness.stop()


def call_for(h, method="GET", path="/records/1", body=None):
    return OboCall(
        method,
        f"http://{h.connector}{path}",
        body,
        (READ if method == "GET" else WRITE,),
    )


def capability(h, grant, call, holder=None, ttl_s=120):
    holder = holder or CapabilityHolder()
    token = h.broker.mint_capability(grant.id, holder.jkt, ttl_s=ttl_s, bind_call=call)
    return holder, token


async def refused(h, token, proof, call, principal=None) -> str:
    with pytest.raises(OboError) as caught:
        await h.broker.authorize(token, proof, call, principal)
    return caught.value.code


class TestReplay:
    async def test_a_replayed_dpop_proof_is_refused(self, h):
        grant = await h.consent()
        call = call_for(h)
        holder, cap = capability(h, grant, call)
        proof = holder.proof(cap, call.method, call.url, h.clock.now_ms() / 1000)
        first = await h.broker.authorize(cap, proof, call)
        assert first.grant_id == grant.id
        assert await refused(h, cap, proof, call) == "replayed_proof"
        assert grant.used == 1  # the replay was not charged either

    async def test_a_replayed_proof_is_refused_by_the_resource_too(self, h):
        grant = await h.consent()
        await h.call("GET", "/records/1")
        seen = h.resource.seen[-1]["headers"]
        import httpx

        async with httpx.AsyncClient() as client:
            port = h.resource.port
            again = await client.get(
                f"http://127.0.0.1:{port}/records/1",
                headers={
                    "host": h.resource.host,
                    "authorization": seen["authorization"],
                    "dpop": seen["dpop"],
                },
            )
        assert again.status_code == 401 and grant.state is GrantState.ACTIVE

    async def test_a_replayed_proof_is_refused_by_the_idp(self, h):
        proof = DpopSigner().proof(
            "POST", f"{h.env.idp.issuer}/token", now_s=h.clock.now_ms() / 1000
        )
        form = {
            "grant_type": "refresh_token",
            "refresh_token": "x",
            "client_id": "harness-broker",
        }
        headers = {"dpop": proof}
        first = h.env.idp.handle("POST", f"{h.env.idp.issuer}/token", headers, form)
        assert first.body["error"] == "invalid_client"  # no client key: stopped earlier
        # authenticate properly, then replay the SAME proof
        env = h.env
        form = {"grant_type": "refresh_token", "refresh_token": "x"}
        env.adapter._client_auth(form)
        one = env.idp.handle("POST", f"{env.idp.issuer}/token", headers, form)
        assert one.body["error"] == "invalid_grant"  # the proof itself was accepted
        form2 = {"grant_type": "refresh_token", "refresh_token": "x"}
        env.adapter._client_auth(form2)
        two = env.idp.handle("POST", f"{env.idp.issuer}/token", headers, form2)
        assert (
            two.body["error"] == "invalid_dpop_proof"
            and "replayed" in two.body["error_description"]
        )


class TestAudienceAndBinding:
    async def test_a_token_for_another_audience_is_refused_by_the_resource(self, h):
        await h.consent()
        await h.call("GET", "/records/1")
        seen = h.resource.seen[-1]["headers"]
        other = ResourceVerifier(
            h.env.idp,
            audience="api://someone-else",
            now_s=lambda: h.clock.now_ms() / 1000,
        )
        claims, (status, error, _) = other.verify(
            seen, "GET", f"http://{h.resource.host}/records/1"
        )
        assert claims is None and status == 401

    async def test_a_dpop_bound_token_is_useless_without_its_key(self, h):
        await h.consent()
        await h.call("GET", "/records/1")
        token = h.resource.seen[-1]["headers"]["authorization"].split(" ", 1)[1]
        thief = DpopSigner()
        verifier = ResourceVerifier(
            h.env.idp, audience="api://orders", now_s=lambda: h.clock.now_ms() / 1000
        )
        url = f"http://{h.resource.host}/records/1"
        as_bearer, _ = verifier.verify({"authorization": f"Bearer {token}"}, "GET", url)
        assert as_bearer is None  # a bound token must not be used as Bearer
        forged = thief.proof(
            "GET", url, now_s=h.clock.now_ms() / 1000, access_token=token
        )
        stolen, _ = verifier.verify(
            {"authorization": f"DPoP {token}", "dpop": forged}, "GET", url
        )
        assert stolen is None

    async def test_the_idp_issued_token_is_bound_to_one_resource(self, h):
        grant = await h.consent()
        assert grant.connector == h.connector
        await h.call("GET", "/records/1")
        claims = h.resource.seen[-1]["claims"]
        assert (
            claims["resource"] == f"http://{h.connector}"
            and claims["aud"] == "api://orders"
        )
        assert "refresh_token" not in json.dumps(claims)


class TestWideningAndExpiry:
    async def test_widened_child_grants_are_refused_on_every_dimension(self, h):
        root = await h.consent()
        attempts = [
            h.child_limits(root, scopes=frozenset({READ, WRITE, "x"})),
            h.child_limits(root, hosts=frozenset({"other.test"})),
            h.child_limits(root, methods=frozenset({"GET", "DELETE"})),
            h.child_limits(root, budget=10_000),
            h.child_limits(root, expires_at_ms=root.limits.expires_at_ms + 1),
            h.child_limits(root, max_depth=root.limits.max_depth),
            h.child_limits(root, hosts=frozenset({"*"})),
        ]
        for limits in attempts:
            with pytest.raises(AttenuationError):
                h.broker.mint_child(root.id, worker="w", limits=limits)
        assert h.broker.grants.children(root.id) == []

    async def test_a_child_cannot_outlive_a_revoked_parent(self, h):
        root = await h.consent()
        child = h.broker.mint_child(root.id, worker="w", limits=h.child_limits(root))
        holder, cap = capability(h, child, call_for(h))
        h.broker.set_state(root.id, GrantState.REVOKED, "x")
        proof = holder.proof(cap, "GET", call_for(h).url, h.clock.now_ms() / 1000)
        assert await refused(h, cap, proof, call_for(h)) == "revoked"

    async def test_an_expired_capability_token_is_refused(self, h):
        grant = await h.consent()
        call = call_for(h)
        holder, cap = capability(h, grant, call, ttl_s=60)
        h.clock.set_wall(h.clock.now_ms() + 61_000)
        proof = holder.proof(cap, call.method, call.url, h.clock.now_ms() / 1000)
        assert await refused(h, cap, proof, call) == "expired_capability"

    async def test_capability_lifetime_is_clamped_to_one_to_five_minutes(self, h):
        grant = await h.consent()
        holder = CapabilityHolder()
        from control_plane.agent.adaptive.trust.obo.capability import verify_capability

        for asked, expected in ((1, 60), (120, 120), (86_400, 300)):
            token = h.broker.mint_capability(grant.id, holder.jkt, ttl_s=asked)
            claims = verify_capability(h.broker._key, token)
            assert claims.exp - claims.iat == expected

    async def test_an_expired_grant_is_refused_even_with_a_fresh_capability(self, h):
        grant = await h.consent(
            limits=h.limits(expires_at_ms=h.clock.now_ms() + 90_000)
        )
        h.clock.set_wall(h.clock.now_ms() + 120_000)
        reply = await h.call("GET", "/records/1")
        assert reply.error == "grant_expired" and h.resource.seen == []
        assert grant.state is GrantState.ACTIVE  # expiry is not a state change


class TestCapabilityAbuse:
    async def test_a_stolen_capability_fails_without_the_holders_key(self, h):
        grant = await h.consent()
        call = call_for(h)
        _, cap = capability(h, grant, call)
        thief = CapabilityHolder()
        proof = thief.proof(cap, call.method, call.url, h.clock.now_ms() / 1000)
        assert await refused(h, cap, proof, call) == "bad_proof"

    async def test_a_capability_is_bound_to_the_exact_call(self, h):
        grant = await h.consent()
        bound = call_for(h, "POST", "/records", {"n": 1})
        holder, cap = capability(h, grant, bound)
        for other in (
            call_for(h, "POST", "/records", {"n": 2}),
            call_for(h, "POST", "/other", {"n": 1}),
        ):
            proof = holder.proof(cap, other.method, other.url, h.clock.now_ms() / 1000)
            assert await refused(h, cap, proof, other) == "payload_mismatch"
        assert h.resource.seen == []

    async def test_a_proof_for_another_request_or_token_is_refused(self, h):
        grant = await h.consent()
        call = call_for(h)
        holder, cap = capability(h, grant, call)
        _, other_cap = capability(h, grant, call, holder)
        wrong_token = holder.proof(
            other_cap, call.method, call.url, h.clock.now_ms() / 1000
        )
        wrong_url = holder.proof(
            cap, call.method, call.url + "x", h.clock.now_ms() / 1000
        )
        assert await refused(h, cap, wrong_token, call) == "bad_proof"
        assert await refused(h, cap, wrong_url, call) == "bad_proof"

    async def test_forged_tampered_and_revoked_capabilities_are_refused(self, h):
        grant = await h.consent()
        call = call_for(h)
        holder, cap = capability(h, grant, call)
        proof = holder.proof(cap, call.method, call.url, h.clock.now_ms() / 1000)
        head, body, sig = cap.split(".")
        assert (
            await refused(h, f"{head}.{body}.{sig[:-2]}AA", proof, call)
            == "invalid_capability"
        )
        assert await refused(h, "garbage", proof, call) == "invalid_capability"
        from control_plane.agent.adaptive.trust.obo.jose import decode

        h.broker.revoke_capability(decode(cap)[1]["jti"])
        assert await refused(h, cap, proof, call) == "invalid_capability"

    async def test_the_host_principal_must_match_the_grant(self, h):
        grant = await h.consent()
        call = call_for(h)
        holder, cap = capability(h, grant, call)
        proof = holder.proof(cap, call.method, call.url, h.clock.now_ms() / 1000)
        assert (
            await refused(h, cap, proof, call, OboPrincipal("tenant-a", "user-2"))
            == "principal_mismatch"
        )

    async def test_the_capability_carries_no_upstream_secret(self, h):
        grant = await h.consent()
        await h.call("GET", "/records/1")
        _, cap = capability(h, grant, call_for(h))
        from control_plane.agent.adaptive.trust.obo.jose import decode

        claims = decode(cap)[1]
        assert claims["sub"] == "user-1" and claims["act"]["agent"] == "adaptive"
        assert (
            claims["depth"] == 0
            and claims["cnf"]["jkt"]
            and claims["authorization_details"][0]["payload_hash"]
        )
        blob = json.dumps(claims)
        record = h.broker.custody.get(grant.id, h.principal)
        for secret in (
            *h.broker.minted,
            record.refresh_token,
            record.subject_token,
            SECRET,
        ):
            assert secret not in blob and secret not in cap


class TestClockSkew:
    async def test_small_skew_is_tolerated_large_skew_is_not(self, h):
        grant = await h.consent()
        for skew, expected in (
            (30, None),
            (-30, None),
            (120, "bad_proof"),
            (-120, "bad_proof"),
        ):
            call = call_for(h, path=f"/s{skew}")
            holder, cap = capability(h, grant, call)
            proof = holder.proof(
                cap, call.method, call.url, h.clock.now_ms() / 1000 + skew
            )
            if expected is None:
                assert (await h.broker.authorize(cap, proof, call)).grant_id == grant.id
            else:
                assert await refused(h, cap, proof, call) == expected

    async def test_a_resource_with_a_fast_clock_rejects_a_stale_proof(self, h):
        await h.consent()
        fast = ResourceVerifier(
            h.env.idp,
            audience="api://orders",
            now_s=lambda: h.clock.now_ms() / 1000 + 300,
            check_revocation=False,
        )
        await h.call("GET", "/records/1")
        seen = h.resource.seen[-1]["headers"]
        claims, _ = fast.verify(seen, "GET", f"http://{h.resource.host}/records/1")
        assert claims is None  # the proof (and the token) are stale for it


class TestSecretsNeverLeak:
    async def test_zero_occurrences_of_any_token_in_logs_events_audit_and_replies(
        self, caplog, capsys
    ):
        from control_plane.agent.adaptive.store import MemoryToolStore
        from control_plane.agent.adaptive.testing import FakeClock

        clock = FakeClock()
        store = MemoryToolStore(clock)
        h = await build_harness(dpop=True, auth="secret", store=store, clock=clock)
        try:
            caplog.set_level(logging.DEBUG)
            grant = await h.consent()
            replies = [
                await h.call("GET", "/records/1"),
                await h.call("POST", "/records", {"n": 1}),
                await h.call("GET", "/records/1", user="user-2"),  # refused
            ]
            await h.broker.revoke(grant.id)
            replies.append(await h.call("GET", "/records/1"))
            assert replies[-1].error == "revoked"
        finally:
            await h.stop()
        # tokens were collected while they existed
        canaries = [*h.broker.minted, SECRET]
        assert len(h.broker.minted) >= 2
        seen_by_resource = json.dumps(h.resource.seen, default=str)
        for token in h.broker.minted:  # not vacuous: the resource DID receive them
            assert token in seen_by_resource
        scan = LeakScan(canaries)
        from control_plane.agent.adaptive.domain.scope import Scope

        await scan.log(store, Scope("tenant-a", "user-1"))
        scan.value("audit", h.obo_audit.records)
        scan.value("replies", [(r.status, r.body, r.error, r.sent) for r in replies])
        scan.text("logging", caplog.text)
        out = capsys.readouterr()
        scan.text("stdout", out.out + out.err)
        scan.value("grants", [g.to_dict() for g in h.broker.grants.all()])
        scan.value(
            "repr",
            [
                repr(h.broker.custody.export_ciphertext()),
                repr(h.env.adapter),
                repr(replies),
            ],
        )
        assert scan.scanned_chars > 2000
        assert scan.leaks == [], scan.leaks
