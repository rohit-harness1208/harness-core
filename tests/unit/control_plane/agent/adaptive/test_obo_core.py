"""The OBO building blocks: JOSE, DPoP, the grant table, custody, capability
tokens and the local IdP's own surface."""

import dataclasses

import pytest
from obo_world import build_idp_env

from control_plane.agent.adaptive.testing import FakeClock, SequentialIds
from control_plane.agent.adaptive.trust.obo.capability import (
    CapabilityHolder,
    payload_hash,
    sign_capability,
    verify_capability,
)
from control_plane.agent.adaptive.trust.obo.custody import (
    CustodyRecord,
    LocalKms,
    TokenCustody,
)
from control_plane.agent.adaptive.trust.obo.dpop import (
    DpopSigner,
    ReplayCache,
    normalize_htu,
    verify_proof,
)
from control_plane.agent.adaptive.trust.obo.grants import (
    GrantStore,
    host_allowed,
    host_covered,
)
from control_plane.agent.adaptive.trust.obo.jose import (
    SigningKey,
    b64u,
    decode,
    sign_es256,
    sign_hs256,
    verify_es256,
    verify_hs256,
)
from control_plane.agent.adaptive.trust.obo.types import (
    AttenuationError,
    AuthMode,
    Grant,
    GrantLimits,
    GrantState,
    OboActor,
    OboCall,
    OboPrincipal,
)

NOW = 1_700_000_000


class TestJose:
    def test_es256_round_trip_and_tamper(self):
        key = SigningKey()
        token = sign_es256(key, {"typ": "JWT"}, {"a": 1})
        assert verify_es256(token, key.jwk)
        head, body, sig = token.split(".")
        forged = head + "." + b64u('{"a":2}') + "." + sig
        assert not verify_es256(forged, key.jwk)
        assert not verify_es256(token, SigningKey().jwk)

    def test_alg_none_and_confusion_are_refused(self):
        key = SigningKey()
        none = b64u('{"alg":"none"}') + "." + b64u("{}") + "."
        assert not verify_es256(none, key.jwk)
        hs = sign_hs256(b"k" * 32, {}, {"a": 1})
        assert not verify_es256(hs, key.jwk)  # an HS256 token is not ES256
        es = sign_es256(key, {}, {"a": 1})
        assert not verify_hs256(es, b"k" * 32)

    def test_a_private_jwk_is_never_accepted_as_a_verification_key(self):
        key = SigningKey()
        token = sign_es256(key, {}, {})
        assert not verify_es256(token, {**key.jwk, "d": "AAAA"})


class TestDpop:
    def test_htu_normalisation(self):
        assert (
            normalize_htu("HTTPS://Api.Example.com:443/a/b?q=1#f")
            == "https://api.example.com/a/b"
        )
        assert normalize_htu("http://h:8080/x") == "http://h:8080/x"

    def test_proof_binds_key_method_url_token_and_time(self):
        signer = DpopSigner()
        proof = signer.proof(
            "post", "https://a.test/x?y=1", now_s=NOW, access_token="tok"
        )
        ok = verify_proof(
            proof,
            method="POST",
            url="https://a.test/x",
            now_s=NOW,
            access_token="tok",
            expected_jkt=signer.jkt,
        )
        assert ok.ok and ok.jkt == signer.jkt
        bad = dict(method="POST", url="https://a.test/x", now_s=NOW)
        assert verify_proof(
            proof, **{**bad, "method": "GET"}, access_token="tok"
        ).why.startswith("request mismatch")
        assert verify_proof(
            proof, **{**bad, "url": "https://a.test/y"}, access_token="tok"
        ).why.startswith("request mismatch")
        assert verify_proof(proof, **bad, access_token="other").why == "ath mismatch"
        assert verify_proof(
            proof, **bad, access_token="tok", expected_jkt="zzz"
        ).why.startswith("key does not")

    def test_clock_skew_window(self):
        signer = DpopSigner()
        proof = signer.proof("GET", "https://a.test/x", now_s=NOW)
        args = dict(method="GET", url="https://a.test/x")
        assert verify_proof(proof, now_s=NOW + 59, **args).ok  # inside the skew
        assert verify_proof(proof, now_s=NOW - 59, **args).ok
        assert verify_proof(proof, now_s=NOW + 61, **args).why == "stale"
        assert verify_proof(proof, now_s=NOW - 61, **args).why == "stale"

    def test_replay_cache_remembers_for_the_whole_window(self):
        cache = ReplayCache()
        assert cache.check_and_add("j1", NOW)
        assert not cache.check_and_add("j1", NOW + 100)  # still verifiable
        assert cache.check_and_add("j1", NOW + 1000)  # long forgotten


class TestGrantTable:
    def make(self):
        clock = FakeClock()
        changes = []
        store = GrantStore(clock, SequentialIds(), changes.append)
        root = store.mint_root(
            principal=OboPrincipal("t", "rep"),
            actor=OboActor("adaptive", "r1"),
            connector="crm",
            mode=AuthMode.OBO_EXCHANGE,
            limits=GrantLimits(
                frozenset({"read", "write"}),
                frozenset({"*.crm.example.com", "api.example.com"}),
                frozenset({"GET", "POST"}),
                10,
                clock.now_ms() + 600_000,
                2,
            ),
        )
        return clock, store, root, changes

    def child_limits(self, root, **over):
        base = dict(
            scopes=frozenset({"read"}),
            hosts=frozenset({"eu.crm.example.com"}),
            methods=frozenset({"GET"}),
            budget=3,
            expires_at_ms=root.limits.expires_at_ms - 1000,
            max_depth=1,
        )
        base.update(over)
        return GrantLimits(**base)

    @pytest.mark.parametrize(
        "over,why",
        [
            (dict(scopes=frozenset({"read", "admin"})), "scopes"),
            (dict(hosts=frozenset({"evil.example.net"})), "hosts"),
            (dict(hosts=frozenset({"*.example.com"})), "hosts"),
            (dict(methods=frozenset({"GET", "DELETE"})), "methods"),
            (dict(budget=11), "budget"),
            (dict(expires_at_ms=10**15), "expiry"),
            (dict(max_depth=2), "depth"),
        ],
    )
    def test_a_child_is_never_wider_than_its_parent(self, over, why):
        _, store, root, _ = self.make()
        with pytest.raises(AttenuationError, match=why):
            store.mint_child(
                root.id, worker="w", limits=self.child_limits(root, **over)
            )

    def test_a_narrower_child_is_minted_and_inherits_identity(self):
        _, store, root, _ = self.make()
        child = store.mint_child(root.id, worker="w", limits=self.child_limits(root))
        assert child.principal == root.principal and child.connector == "crm"
        assert child.depth == 1 and child.actor.chain == ("adaptive", "w")
        grandchild = store.mint_child(
            child.id,
            worker="w2",
            limits=self.child_limits(root, max_depth=0, budget=1),
        )
        assert grandchild.depth == 2
        with pytest.raises(AttenuationError, match="may not delegate"):
            store.mint_child(
                grandchild.id,
                worker="w3",
                limits=self.child_limits(root, max_depth=0, budget=1),
            )

    def test_budget_is_charged_up_the_chain(self):
        _, store, root, _ = self.make()
        child = store.mint_child(
            root.id, worker="w", limits=self.child_limits(root, budget=2)
        )
        assert store.charge(child) and store.charge(child)
        assert not store.charge(child)  # its own budget
        assert root.used == 2
        with pytest.raises(AttenuationError, match="budget"):  # remaining 8
            store.mint_child(
                root.id, worker="w", limits=self.child_limits(root, budget=9)
            )

    def test_revocation_cascades_and_is_terminal(self):
        _, store, root, changes = self.make()
        a = store.mint_child(root.id, worker="a", limits=self.child_limits(root))
        b = store.mint_child(
            a.id, worker="b", limits=self.child_limits(root, max_depth=0)
        )
        store.set_state(root.id, GrantState.REVOKED, "rep disconnected")
        assert {g.state for g in (root, a, b)} == {GrantState.REVOKED}
        assert [c.cascade_from for c in changes] == [None, root.id, root.id]
        assert store.set_state(root.id, GrantState.ACTIVE, "again") == []
        assert root.state is GrantState.REVOKED
        assert store.usability(b)

    def test_suspension_cascades_but_reactivation_is_per_grant(self):
        _, store, root, _ = self.make()
        child = store.mint_child(root.id, worker="a", limits=self.child_limits(root))
        store.set_state(root.id, GrantState.NEEDS_RECONSENT, "invalid_grant")
        assert child.state is GrantState.NEEDS_RECONSENT
        assert (
            store.set_state(child.id, GrantState.ACTIVE, "x") == []
        )  # parent not active
        store.set_state(root.id, GrantState.ACTIVE, "re-consented")
        assert (
            child.state is GrantState.NEEDS_RECONSENT
        )  # re-minted or resumed explicitly

    def test_expiry_of_any_ancestor_ends_use(self):
        clock, store, root, _ = self.make()
        child = store.mint_child(root.id, worker="a", limits=self.child_limits(root))
        assert store.usability(child) is None
        clock.set_wall(root.limits.expires_at_ms + 1)
        assert store.usability(child) == "expired"

    def test_the_newest_root_wins_so_a_revoked_one_is_not_skipped(self):
        clock, store, root, _ = self.make()
        store.set_state(root.id, GrantState.REVOKED, "x")
        clock.set_wall(clock.now_ms() + 10)
        found = store.root_for(root.principal, "crm")
        assert found is root and found.state is GrantState.REVOKED

    def test_host_patterns(self):
        assert host_covered("a.crm.example.com", "*.crm.example.com")
        assert not host_covered("crm.example.com", "*.crm.example.com")
        assert not host_covered("a.example.com", "*.crm.example.com")
        assert host_allowed("api.example.com:8443", frozenset({"api.example.com"}))
        assert not host_allowed(
            "api.example.com.evil.net", frozenset({"*.example.com"})
        )

    def test_round_trip_through_a_snapshot(self):
        _, store, root, _ = self.make()
        again = Grant.from_dict(root.to_dict())
        assert again == root


class TestCustody:
    def make(self, events=None):
        clock = FakeClock()
        kms = LocalKms()
        audit = (lambda e: events.append(e)) if events is not None else None
        return TokenCustody(kms, clock.now_ms, audit), kms

    PRINCIPAL = OboPrincipal("t", "rep")

    def test_round_trip_rotation_and_audit_without_values(self):
        events = []
        custody, _ = self.make(events)
        custody.put("g1", self.PRINCIPAL, CustodyRecord(refresh_token="rt-secret-1"))
        assert custody.get("g1", self.PRINCIPAL).refresh_token == "rt-secret-1"
        custody.rotate("g1", self.PRINCIPAL, refresh_token="rt-secret-2")
        record = custody.get("g1", self.PRINCIPAL)
        assert record.refresh_token == "rt-secret-2" and record.rotations == 1
        custody.delete("g1")
        assert custody.get("g1", self.PRINCIPAL) is None
        actions = [e.action for e in events]
        assert {"put", "get", "rotate", "delete", "miss"} <= set(actions)
        assert "rt-secret" not in repr(events)

    def test_ciphertext_holds_no_plaintext_and_is_bound_to_grant_and_principal(self):
        custody, kms = self.make()
        custody.put("g1", self.PRINCIPAL, CustodyRecord(refresh_token="rt-secret-1"))
        blob = custody.export_ciphertext()
        assert "rt-secret-1" not in repr(blob)
        events = []
        other = TokenCustody(kms, lambda: 0, events.append)
        other.import_ciphertext(blob)
        assert other.get("g1", self.PRINCIPAL).refresh_token == "rt-secret-1"
        assert other.get("g1", OboPrincipal("t", "someone-else")) is None  # AAD
        other.import_ciphertext({"g2": blob["g1"]})  # moved to another grant
        assert other.get("g2", self.PRINCIPAL) is None
        assert [e.action for e in events].count("tamper") == 2

    def test_a_different_master_key_cannot_open_it(self):
        custody, _ = self.make()
        custody.put("g1", self.PRINCIPAL, CustodyRecord(refresh_token="rt"))
        stranger = TokenCustody(LocalKms(), lambda: 0)
        stranger.import_ciphertext(custody.export_ciphertext())
        assert stranger.get("g1", self.PRINCIPAL) is None


class TestCapability:
    def test_payload_hash_binds_method_url_and_body(self):
        base = OboCall("POST", "https://a.test/x?q=1", {"n": 1})
        h = payload_hash(base)
        assert h == payload_hash(OboCall("post", "HTTPS://A.test/x?q=1", {"n": 1}))
        for other in (
            OboCall("PUT", "https://a.test/x?q=1", {"n": 1}),
            OboCall("POST", "https://a.test/x?q=2", {"n": 1}),
            OboCall("POST", "https://a.test/y?q=1", {"n": 1}),
            OboCall("POST", "https://a.test/x?q=1", {"n": 2}),
            OboCall("POST", "https://b.test/x?q=1", {"n": 1}),
        ):
            assert payload_hash(other) != h

    def test_signed_and_tamper_evident(self):
        from control_plane.agent.adaptive.trust.obo.capability import CapabilityClaims

        claims = CapabilityClaims(
            "rep", "t", {"agent": "a"}, "g", "crm", (), "jkt", 0, NOW, NOW + 60, "j"
        )
        token = sign_capability(b"k" * 32, claims)
        assert verify_capability(b"k" * 32, token) == claims
        assert verify_capability(b"x" * 32, token) is None
        head, body, sig = token.split(".")
        edited = decode(token)[1] | {"sub": "boss"}
        import json

        forged = f"{head}.{b64u(json.dumps(edited))}.{sig}"
        assert verify_capability(b"k" * 32, forged) is None

    def test_holder_proofs_are_bound_to_the_token(self):
        holder = CapabilityHolder()
        proof = holder.proof("cap-token", "GET", "https://a.test/x", NOW)
        assert verify_proof(
            proof,
            method="GET",
            url="https://a.test/x",
            now_s=NOW,
            access_token="cap-token",
            expected_jkt=holder.jkt,
        ).ok
        assert not verify_proof(
            proof,
            method="GET",
            url="https://a.test/x",
            now_s=NOW,
            access_token="another-token",
        ).ok


class TestLocalIdpSurface:
    async def test_metadata_jwks_and_introspection(self):
        env = await build_idp_env(auth="secret")
        try:
            meta = env.idp.handle(
                "GET",
                "https://idp.local.test/.well-known/oauth-authorization-server",
                {},
                {},
            )
            assert (
                "urn:ietf:params:oauth:grant-type:token-exchange"
                in meta.body["grant_types_supported"]
            )
            assert (
                env.idp.handle("GET", "https://idp.local.test/jwks", {}, {}).body[
                    "keys"
                ][0]["alg"]
                == "ES256"
            )
            subject = await env.consented()
            form = {
                "client_id": "harness-broker",
                "client_secret": env.adapter._secret,
                "token": subject.access_token,
            }
            live = env.idp.handle("POST", "https://idp.local.test/introspect", {}, form)
            assert live.body["active"] and live.body["sub"] == "user-1"
            await env.adapter.revoke(subject.refresh_token)
            dead = env.idp.handle("POST", "https://idp.local.test/introspect", {}, form)
            assert dead.body == {"active": False}
        finally:
            await env.stop()

    async def test_consent_cannot_exceed_the_admins_registration(self):
        env = await build_idp_env(auth="secret")
        try:
            with pytest.raises(PermissionError):
                env.code(scopes={"orders.read", "orders.admin"})
            with pytest.raises(PermissionError):
                env.idp.consent(
                    tenant="other-tenant",
                    user="u",
                    client_id="harness-broker",
                    scopes={"orders.read"},
                    redirect_uri="https://app.local.test/cb",
                    code_challenge="x",
                )
        finally:
            await env.stop()


def test_dataclass_grant_limits_are_immutable():
    limits = GrantLimits(frozenset(), frozenset(), frozenset(), 1, 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        limits.budget = 2  # type: ignore[misc]
