"""Conformance suite: what ANY ``IdentityProvider`` adapter must do against a
standards-conformant authorization server. A real-IdP adapter (Entra, Okta,
Keycloak profile) subclasses ``OboAdapterConformance`` and supplies an ``env``
fixture exposing ``adapter``, ``consented()``, ``code()`` and ``idp`` ground
truth; the same assertions then hold for it.
"""

import json

import pytest
from obo_world import AUDIENCE, READ, WRITE

from control_plane.agent.adaptive.trust.obo.idp import IdpError
from control_plane.agent.adaptive.trust.obo.jose import decode
from control_plane.agent.adaptive.trust.obo.types import OboActor

ORIGIN = "https://orders.example.com"
ACTOR = OboActor("adaptive", "run-9", ("adaptive", "worker-a"))


def claims_of(token):
    return decode(token.access_token)[1]


class OboAdapterConformance:
    async def test_authorization_code_with_pkce_yields_subject_and_refresh(self, env):
        token = await env.consented()
        assert token.access_token and token.refresh_token
        assert set(token.scope.split()) == {READ, WRITE}

    async def test_a_wrong_pkce_verifier_is_a_dead_grant(self, env):
        code, _ = env.code()
        with pytest.raises(IdpError) as caught:
            await env.adapter.exchange_code(
                code=code, redirect_uri="https://app.local.test/cb", code_verifier="x"
            )
        assert caught.value.kind == "needs_reconsent" and caught.value.grant_dead

    async def test_exchange_is_resource_bound_with_sub_act_and_attenuated_scope(
        self, env
    ):
        subject = await env.consented()
        token = await env.adapter.exchange(
            subject_token=subject.access_token,
            actor=ACTOR,
            resource=ORIGIN,
            audience=AUDIENCE,
            scopes=[READ],
        )
        claims = claims_of(token)
        assert claims["sub"] == "user-1" and claims["aud"] == AUDIENCE
        assert claims["resource"] == ORIGIN
        assert claims["scope"] == READ  # attenuated: consent allowed read+write
        assert claims["act"] == {
            "sub": "adaptive",
            "run_id": "run-9",
            "chain": ["adaptive", "worker-a"],
        }
        assert not token.refresh_token  # an exchanged token is never renewable
        assert claims["exp"] - claims["iat"] <= 300

    async def test_scope_wider_than_the_subject_is_refused(self, env):
        subject = await env.consented(scopes={READ})
        with pytest.raises(IdpError) as caught:
            await env.adapter.exchange(
                subject_token=subject.access_token,
                actor=ACTOR,
                resource=ORIGIN,
                scopes=[READ, WRITE],
            )
        assert caught.value.kind == "invalid_scope" and not caught.value.grant_dead

    async def test_unregistered_resource_and_foreign_audience_are_refused(self, env):
        subject = await env.consented()
        for resource, audience in (
            ("https://evil.example.net", ""),
            (ORIGIN, "api://something-else"),
        ):
            with pytest.raises(IdpError) as caught:
                await env.adapter.exchange(
                    subject_token=subject.access_token,
                    actor=ACTOR,
                    resource=resource,
                    audience=audience,
                    scopes=[READ],
                )
            assert caught.value.kind == "invalid_target"

    async def test_authorization_details_carry_the_payload_hash(self, env):
        subject = await env.consented()
        details = [
            {
                "type": "connector_call",
                "locations": [ORIGIN],
                "actions": ["POST"],
                "scopes": [WRITE],
                "payload_hash": "ab" * 32,
            }
        ]
        token = await env.adapter.exchange(
            subject_token=subject.access_token,
            actor=ACTOR,
            resource=ORIGIN,
            scopes=[WRITE],
            authorization_details=details,
        )
        assert claims_of(token)["authorization_details"] == details
        assert token.authorization_details[0]["payload_hash"] == "ab" * 32

    async def test_authorization_details_outside_the_resource_are_refused(self, env):
        subject = await env.consented()
        with pytest.raises(IdpError) as caught:
            await env.adapter.exchange(
                subject_token=subject.access_token,
                actor=ACTOR,
                resource=ORIGIN,
                scopes=[READ],
                authorization_details=[
                    {
                        "type": "connector_call",
                        "locations": ["https://elsewhere.example.com"],
                    }
                ],
            )
        assert caught.value.error == "invalid_authorization_details"

    async def test_an_actor_the_idp_does_not_know_is_refused(self, env):
        from control_plane.agent.adaptive.trust.obo.jose import SigningKey

        subject = await env.consented()
        env.adapter.actor_key = SigningKey()  # not the registered actor key
        with pytest.raises(IdpError) as caught:
            await env.adapter.exchange(
                subject_token=subject.access_token,
                actor=ACTOR,
                resource=ORIGIN,
                scopes=[READ],
            )
        assert caught.value.kind == "denied"

    async def test_refresh_rotates_and_a_reused_token_kills_the_family(self, env):
        subject = await env.consented()
        first = subject.refresh_token
        second = await env.adapter.refresh(refresh_token=first)
        assert second.refresh_token and second.refresh_token != first
        with pytest.raises(IdpError) as caught:  # a stolen copy comes back
            await env.adapter.refresh(refresh_token=first)
        assert caught.value.kind == "needs_reconsent"
        with pytest.raises(IdpError) as caught:  # so the legitimate one dies too
            await env.adapter.refresh(refresh_token=second.refresh_token)
        assert caught.value.grant_dead

    async def test_refresh_can_be_bound_to_a_resource_and_narrowed(self, env):
        subject = await env.consented()
        token = await env.adapter.refresh(
            refresh_token=subject.refresh_token, resource=ORIGIN, scopes=[READ]
        )
        claims = claims_of(token)
        assert claims["aud"] == AUDIENCE and claims["scope"] == READ

    async def test_revocation_at_the_idp_kills_refresh_and_exchange(self, env):
        subject = await env.consented()
        assert await env.adapter.revoke(subject.refresh_token) is True
        with pytest.raises(IdpError) as caught:
            await env.adapter.refresh(refresh_token=subject.refresh_token)
        assert caught.value.kind == "needs_reconsent"
        with pytest.raises(IdpError) as caught:  # the subject token died with it
            await env.adapter.exchange(
                subject_token=subject.access_token,
                actor=ACTOR,
                resource=ORIGIN,
                scopes=[READ],
            )
        assert caught.value.kind == "needs_reconsent"

    async def test_withdrawn_consent_is_a_dead_grant_not_a_retry(self, env):
        subject = await env.consented()
        assert env.idp.revoke_user("tenant-a", "user-1") == 1
        with pytest.raises(IdpError) as caught:
            await env.adapter.refresh(refresh_token=subject.refresh_token)
        assert caught.value.grant_dead

    async def test_unreachable_or_failing_idp_is_retryable_never_a_dead_grant(
        self, env
    ):
        subject = await env.consented()
        env.idp.fail_next = (503, "temporarily_unavailable")
        with pytest.raises(IdpError) as caught:
            await env.adapter.refresh(refresh_token=subject.refresh_token)
        assert caught.value.kind == "unavailable" and not caught.value.grant_dead
        # the very same refresh token still works afterwards
        assert (
            await env.adapter.refresh(refresh_token=subject.refresh_token)
        ).access_token

    async def test_bad_client_authentication_is_refused_without_leaking(self, env):
        env.adapter._secret = "wrong"
        env.adapter._client_key = None
        with pytest.raises(IdpError) as caught:
            await env.adapter.refresh(refresh_token="rt_x")
        assert caught.value.error == "invalid_client"
        assert "wrong" not in repr(caught.value) and "wrong" not in repr(env.adapter)

    async def test_tokens_are_dpop_bound_exactly_when_the_adapter_uses_dpop(self, env):
        subject = await env.consented()
        token = await env.adapter.exchange(
            subject_token=subject.access_token,
            actor=ACTOR,
            resource=ORIGIN,
            scopes=[READ],
        )
        claims = claims_of(token)
        if env.adapter.dpop is not None:
            assert token.token_type == "DPoP"
            assert claims["cnf"]["jkt"] == env.adapter.dpop.jkt
        else:
            assert token.token_type == "Bearer" and "cnf" not in claims

    async def test_secrets_never_appear_in_reprs_or_errors(self, env):
        subject = await env.consented()
        text = json.dumps([repr(subject), repr(env.adapter)])
        assert subject.access_token not in text
        assert subject.refresh_token not in text
