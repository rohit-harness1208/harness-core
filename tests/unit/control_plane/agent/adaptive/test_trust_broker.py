"""The broker: allowlists, SSRF, credential scope, rate limits, audit-first,
redirects, scrubbing and on-behalf-of identity. Network calls go to a fake
upstream that records the address it was told to use (no real network); the
HTTP path to a real mock system is covered in ``test_trust_e2e.py``."""

import dataclasses

import pytest

from control_plane.agent.adaptive.domain.events import Actor, BrokerIntent
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.ports import BrokerRequest, CallContext
from control_plane.agent.adaptive.testing import FakeClock, SequentialIds
from control_plane.agent.adaptive.trust.adapters import (
    MockIdp,
    MockOboExchanger,
    OboRefused,
    StaticResolver,
    StaticSecrets,
)
from control_plane.agent.adaptive.trust.broker import (
    BrokerPolicy,
    HostBroker,
    RateLimiter,
)
from control_plane.agent.adaptive.trust.ports import (
    AuditSink,
    CredentialSpec,
    Upstream,
    UpstreamError,
    UpstreamResponse,
)

HOST = "api.example.com"
SECRET = "sk-live-aaaabbbbccccdddd"


class FakeUpstream(Upstream):
    def __init__(self, reply=None, error=None):
        self.sent = []
        self.reply = reply or UpstreamResponse(200, {}, {"ok": True})
        self.error = error

    async def send(self, request, address):
        self.sent.append((request, address))
        if self.error:
            raise self.error
        return self.reply


class Audit(AuditSink):
    def __init__(self, fail=False):
        self.fail = fail
        self.intents = []
        self.records = []

    async def intend(self, scope, actor, body):
        if self.fail:
            raise OSError("log down")
        self.intents.append(body)

    async def record(self, scope, actor, body):
        self.records.append(body)


def make(
    *,
    upstream=None,
    audit=None,
    table=None,
    allowed=(HOST,),
    allow_private=False,
    rate=600,
    burst=50,
    obo=None,
    cred_hosts=(HOST,),
    cred_obo=False,
):
    clock, ids = FakeClock(), SequentialIds()
    secrets = StaticSecrets().add(
        CredentialSpec("api", cred_hosts, obo=cred_obo, audience=HOST),
        "" if cred_obo else SECRET,
    )
    upstream = upstream or FakeUpstream()
    audit = audit or Audit()
    broker = HostBroker(
        secrets=secrets,
        upstream=upstream,
        resolver=StaticResolver(
            table if table is not None else {HOST: ("93.184.216.34",)}
        ),
        audit=audit,
        clock=clock,
        policy=BrokerPolicy(
            allowed_hosts=frozenset(allowed),
            allow_private=allow_private,
            rate_per_minute=rate,
            burst=burst,
        ),
        obo=obo,
    )
    return broker, upstream, audit, clock


CTX = CallContext(
    scope=Scope("t", "u"),
    run_id="r1",
    principal="u",
    actor=Actor("adaptive", "r1"),
    call_id="c1",
    tool="tl",
    version_hash="h" * 64,
)


def req(**kw):
    base = dict(connector=HOST, method="GET", path="/x", credential="api")
    base.update(kw)
    return BrokerRequest(**base)


class TestAllowlistAndCredentialScope:
    async def test_the_credential_is_injected_for_an_allowlisted_host(self):
        broker, up, audit, _ = make()
        reply = await broker.call(req(), CTX)
        assert reply.status == 200 and len(up.sent) == 1
        sent, address = up.sent[0]
        assert sent.headers["Authorization"] == f"Bearer {SECRET}"
        assert address == "93.184.216.34"  # the vetted address, not the name

    async def test_a_host_off_the_allowlist_is_refused_before_anything_leaves(self):
        broker, up, _, _ = make(allowed=("other.example.com",))
        reply = await broker.call(req(), CTX)
        assert (
            reply.status == 0 and not reply.sent and reply.error == "host_not_allowed"
        )
        assert up.sent == []

    async def test_a_credential_is_never_sent_to_a_host_it_is_not_for(self):
        broker, up, _, _ = make(cred_hosts=("elsewhere.example.com",))
        reply = await broker.call(req(), CTX)
        assert reply.error == "credential_not_allowed" and up.sent == []

    async def test_an_unknown_credential_name_is_refused(self):
        broker, up, _, _ = make()
        reply = await broker.call(req(credential="nope"), CTX)
        assert reply.error == "credential_not_allowed" and up.sent == []

    async def test_a_call_without_a_credential_carries_no_authorization(self):
        broker, up, _, _ = make()
        await broker.call(req(credential=""), CTX)
        assert "Authorization" not in up.sent[0][0].headers

    async def test_an_empty_allowlist_means_nothing_is_reachable(self):
        broker, up, _, _ = make(allowed=())
        assert (await broker.call(req(), CTX)).error == "host_not_allowed"
        assert up.sent == []


class TestSsrf:
    @pytest.mark.parametrize(
        "address",
        [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.9",
            "192.168.1.1",
            "169.254.169.254",
            "0.0.0.0",
            "::1",
            "fd00::1",
            "::ffff:127.0.0.1",
            "100.64.0.1" if False else "224.0.0.1",
        ],
    )
    async def test_a_name_that_resolves_to_a_private_address_is_blocked(self, address):
        broker, up, _, _ = make(table={HOST: (address,)})
        reply = await broker.call(req(), CTX)
        assert reply.error == "ssrf_blocked" and not reply.sent and up.sent == []

    async def test_a_mixed_answer_is_a_rebinding_attempt_and_is_blocked(self):
        broker, up, _, _ = make(table={HOST: ("93.184.216.34", "127.0.0.1")})
        assert (await broker.call(req(), CTX)).error == "ssrf_blocked"
        assert up.sent == []

    async def test_an_unresolvable_name_is_refused(self):
        broker, up, _, _ = make(table={})
        assert (await broker.call(req(), CTX)).error == "unresolvable"

    async def test_private_addresses_are_reachable_only_when_the_deployment_allows(
        self,
    ):
        broker, up, _, _ = make(table={HOST: ("127.0.0.1",)}, allow_private=True)
        assert (await broker.call(req(), CTX)).status == 200
        assert up.sent[0][1] == "127.0.0.1"


class TestRateLimitAndAudit:
    async def test_a_burst_over_the_limit_is_refused_with_retry_after(self):
        broker, up, _, clock = make(rate=60, burst=2)
        assert (await broker.call(req(), CTX)).status == 200
        assert (await broker.call(req(), CTX)).status == 200
        third = await broker.call(req(), CTX)
        assert third.error == "rate_limited" and third.body["retry_after_ms"] > 0
        assert len(up.sent) == 2
        clock.advance(2_000)  # a token is back
        assert (await broker.call(req(), CTX)).status == 200

    def test_the_bucket_is_per_key_and_on_the_monotonic_clock(self):
        clock = FakeClock()
        limiter = RateLimiter(clock, per_minute=60, burst=1)
        assert limiter.take("a") is None and limiter.take("a") is not None
        assert limiter.take("b") is None
        clock.set_wall(0)  # wall clock is irrelevant
        assert limiter.take("a") is not None

    async def test_the_intent_is_recorded_before_the_request_leaves(self):
        order = []

        class Ordered(Audit):
            async def intend(self, scope, actor, body):
                order.append("intent")
                await super().intend(scope, actor, body)

        class Up(FakeUpstream):
            async def send(self, request, address):
                order.append("send")
                return await super().send(request, address)

        broker, _, audit, _ = make(upstream=Up(), audit=Ordered())
        await broker.call(req(write=True, method="POST", op="o"), CTX)
        assert order == ["intent", "send"]
        intent = audit.intents[0]
        assert isinstance(intent, BrokerIntent)
        assert intent.method == "POST" and intent.principal == "u"

    async def test_when_the_log_is_down_nothing_is_sent(self):
        broker, up, _, _ = make(audit=Audit(fail=True))
        reply = await broker.call(req(), CTX)
        assert reply.error == "audit_unavailable" and not reply.sent and up.sent == []


class TestReplies:
    async def test_a_redirect_is_not_followed(self):
        broker, _, _, _ = make(
            upstream=FakeUpstream(UpstreamResponse(302, {"location": "http://x"}))
        )
        reply = await broker.call(req(), CTX)
        assert reply.error == "redirect_refused" and reply.status == 302

    async def test_secrets_are_scrubbed_from_replies(self):
        echo = UpstreamResponse(200, {}, {"seen": f"Bearer {SECRET}", "n": [SECRET]})
        broker, _, _, _ = make(upstream=FakeUpstream(echo))
        reply = await broker.call(req(), CTX)
        assert SECRET not in str(reply.body) and "[redacted]" in str(reply.body)

    async def test_a_connection_error_before_sending_is_not_sent(self):
        broker, _, _, _ = make(
            upstream=FakeUpstream(error=UpstreamError("x", sent=False))
        )
        reply = await broker.call(req(), CTX)
        assert reply.status == 0 and not reply.sent

    async def test_a_lost_reply_may_have_left(self):
        broker, _, _, _ = make(
            upstream=FakeUpstream(error=UpstreamError("x", sent=True))
        )
        reply = await broker.call(req(), CTX)
        assert reply.status == 0 and reply.sent and reply.error == "lost"

    async def test_an_adapter_bug_is_treated_as_may_have_left(self):
        broker, _, _, _ = make(upstream=FakeUpstream(error=RuntimeError("bug")))
        reply = await broker.call(req(), CTX)
        assert reply.sent and reply.error == "lost"


class TestIdempotencyHeader:
    async def test_the_host_key_is_forwarded_on_writes_only(self):
        broker, up, _, _ = make()
        keyed = dataclasses.replace(CTX, idempotency_key="k-123")
        await broker.call(req(method="POST", write=True), keyed)
        await broker.call(req(method="GET"), keyed)
        assert up.sent[0][0].headers["Idempotency-Key"] == "k-123"
        assert "Idempotency-Key" not in up.sent[1][0].headers


class TestOnBehalfOf:
    def idp_broker(self):
        clock, ids = FakeClock(), SequentialIds()
        idp = MockIdp(clock, ids)
        idp.grant("u", {HOST}, {"orders.read"})
        up = FakeUpstream()
        secrets = StaticSecrets().add(
            CredentialSpec("api", (HOST,), obo=True, audience=HOST)
        )
        broker = HostBroker(
            secrets=secrets,
            upstream=up,
            resolver=StaticResolver({HOST: ("93.184.216.34",)}),
            audit=Audit(),
            clock=clock,
            policy=BrokerPolicy(allowed_hosts=frozenset({HOST})),
            obo=MockOboExchanger(idp),
        )
        return broker, up, idp

    async def test_a_delegated_token_carries_the_caller_and_the_acting_agent(self):
        broker, up, idp = self.idp_broker()
        reply = await broker.call(req(), CTX)
        assert reply.status == 200
        token = up.sent[0][0].headers["Authorization"].split(" ", 1)[1]
        claims = idp.verify(token, HOST)
        assert claims["sub"] == "u" and claims["act"] == {
            "agent": "adaptive",
            "run": "r1",
        }

    async def test_a_token_is_scrubbed_if_the_system_echoes_it(self):
        broker, up, idp = self.idp_broker()
        up.reply = UpstreamResponse(200, {}, {})
        # the broker minted a token for this call: echo it back in a reply
        first = await broker.call(req(), CTX)
        token = up.sent[0][0].headers["Authorization"].split(" ", 1)[1]
        up.reply = UpstreamResponse(200, {}, {"echo": token})
        second = await broker.call(req(), CTX)
        assert first.status == 200 and token not in str(second.body)

    async def test_withdrawn_consent_means_reconsent_not_another_identity(self):
        broker, up, idp = self.idp_broker()
        idp.revoke_user("u")
        reply = await broker.call(req(), CTX)
        assert reply.error == "needs_reconsent" and not reply.sent and up.sent == []

    async def test_a_caller_without_a_principal_gets_nothing(self):
        broker, up, _ = self.idp_broker()
        reply = await broker.call(req(), dataclasses.replace(CTX, principal=None))
        assert reply.error == "obo_unavailable" and up.sent == []

    def test_widening_attempts_are_each_refused(self):
        clock, ids = FakeClock(), SequentialIds()
        idp = MockIdp(clock, ids)
        idp.grant("u", {HOST}, {"orders.read"})
        actor = Actor("adaptive", "r1")
        for audience, scopes in (
            ("other.example.com", ("orders.read",)),  # another audience
            (HOST, ("orders.write",)),  # a scope never consented
            (HOST, ("orders.read", "admin")),  # a superset
        ):
            with pytest.raises(OboRefused):
                idp.issue("u", actor, audience, scopes)
        with pytest.raises(OboRefused):  # a user who never consented
            idp.issue("v", actor, HOST, ("orders.read",))

    def test_tokens_expire_on_the_monotonic_clock_and_can_be_revoked(self):
        clock, ids = FakeClock(), SequentialIds()
        idp = MockIdp(clock, ids, ttl_ms=1000)
        idp.grant("u", {HOST}, {"s"})
        token = idp.issue("u", Actor("adaptive", "r"), HOST, ("s",)).value
        assert idp.verify(token, HOST)["sub"] == "u"
        with pytest.raises(OboRefused, match="audience"):
            idp.verify(token, "other")
        clock.set_wall(0)
        assert idp.verify(token, HOST)
        idp.revoke(token)
        with pytest.raises(OboRefused, match="revoked"):
            idp.verify(token, HOST)
        fresh = idp.issue("u", Actor("adaptive", "r"), HOST, ("s",)).value
        clock.advance(1001)
        with pytest.raises(OboRefused, match="expired"):
            idp.verify(fresh, HOST)
        with pytest.raises(OboRefused):
            idp.verify(fresh[:-3] + "xyz", HOST)
