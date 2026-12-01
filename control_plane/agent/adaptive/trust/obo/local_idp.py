"""A faithful local identity provider for development and tests. NEVER wired by
``build_trust``; it exists so the OBO code can be proven end to end, and the
conformance suite run, without any real credential.

Standard endpoints (paths under the issuer):

- ``POST /token``: ``authorization_code`` with PKCE (RFC 7636), ``refresh_token``
  with rotation and reuse detection (the whole family is revoked when a used
  refresh token comes back), and ``token-exchange`` (RFC 8693: subject token,
  signed ``actor_token`` becoming the ``act`` claim, ``resource`` binding (RFC
  8707) to registered resources, audience and scope attenuation, RAR
  ``authorization_details`` (RFC 9396) echoed into the token).
- ``POST /introspect`` (RFC 7662), ``POST /revoke`` (RFC 7009), ``GET /jwks``,
  ``GET /.well-known/oauth-authorization-server`` (RFC 8414).
- DPoP (RFC 9449): proofs verified at the token endpoint (key, ``htm``,
  ``htu``, freshness, ``jti`` replay), issued tokens carry ``cnf.jkt`` and are
  ``token_type: DPoP``, and a server nonce (``DPoP-Nonce``, ``use_dpop_nonce``)
  can be required.
- Client authentication: ``client_secret_post`` or ``private_key_jwt``.

Consent is a method (``consent``) in place of a browser: the tenant admin
registers the client with ceilings (``register_client``); a rep's consent can
only narrow them. Time is a callable, so skew and expiry are testable.

``ResourceVerifier`` is the protected-resource side (JWKS signature, ``aud``,
``exp``, ``cnf.jkt`` against the DPoP proof, ``ath``, ``htm``/``htu``, replay,
optional nonce, revocation).
"""

from __future__ import annotations

import dataclasses
import hmac
import json
import secrets
from typing import Any, Callable, Mapping, Optional
from urllib.parse import parse_qsl, urlsplit

import httpx

from control_plane.agent.adaptive.trust.obo.dpop import (
    ReplayCache,
    verify_proof,
)
from control_plane.agent.adaptive.trust.obo.jose import (
    SigningKey,
    decode,
    sha256_b64u,
    sign_es256,
    verify_es256,
)

TOKEN_EXCHANGE = "urn:ietf:params:oauth:grant-type:token-exchange"
RAR_TYPE = "connector_call"


@dataclasses.dataclass
class IdpResponse:
    status: int
    body: dict[str, Any]
    headers: dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class RegisteredClient:
    tenant: str
    client_id: str
    secret: str = dataclasses.field(default="", repr=False)
    jwk: Optional[dict[str, str]] = None  # private_key_jwt
    actor_jwk: Optional[dict[str, str]] = None
    resources: dict[str, str] = dataclasses.field(default_factory=dict)
    scopes: frozenset[str] = frozenset()
    redirect_uris: frozenset[str] = frozenset()
    dpop_required: bool = False


@dataclasses.dataclass
class _Family:
    id: str
    tenant: str
    user: str
    client_id: str
    scopes: frozenset[str]
    refresh: str = ""
    jkt: str = ""
    revoked: bool = False
    used_refresh: set[str] = dataclasses.field(default_factory=set)


class LocalIdp:
    def __init__(
        self,
        issuer: str = "https://idp.local.test",
        *,
        now_s: Callable[[], float],
        access_ttl_s: int = 300,
        require_dpop_nonce: bool = False,
    ) -> None:
        self.issuer = issuer.rstrip("/")
        self.now_s = now_s
        self.access_ttl_s = access_ttl_s
        self.require_dpop_nonce = require_dpop_nonce
        self.key = SigningKey()
        self.clients: dict[str, RegisteredClient] = {}
        self._codes: dict[str, dict[str, Any]] = {}
        self._families: dict[str, _Family] = {}
        self._refresh: dict[str, str] = {}  # refresh token -> family id
        self._jti_family: dict[str, str] = {}
        self._revoked_jti: set[str] = set()
        self._replay = ReplayCache()
        self._assert_replay = ReplayCache()
        self._nonce = secrets.token_urlsafe(12)
        #: every request seen, for assertions (no secrets are stored)
        self.log: list[tuple[str, str]] = []
        self.token_requests = 0
        #: fault knob: the next POST answers (status, error) once
        self.fail_next: Optional[tuple[int, str]] = None

    # ---------- administration (the tenant admin, and a rep's consent) ----------

    def register_client(
        self,
        *,
        tenant: str,
        client_id: str,
        scopes: set[str],
        resources: dict[str, str],
        secret: str = "",
        jwk: Optional[dict[str, str]] = None,
        actor_jwk: Optional[dict[str, str]] = None,
        redirect_uris: Optional[set[str]] = None,
        dpop_required: bool = False,
    ) -> RegisteredClient:
        client = RegisteredClient(
            tenant,
            client_id,
            secret,
            jwk,
            actor_jwk,
            dict(resources),
            frozenset(scopes),
            frozenset(redirect_uris or {"https://app.local.test/cb"}),
            dpop_required,
        )
        self.clients[client_id] = client
        return client

    def consent(
        self,
        *,
        tenant: str,
        user: str,
        client_id: str,
        scopes: set[str],
        redirect_uri: str,
        code_challenge: str,
    ) -> str:
        """The rep authorises inside the admin's registration. Returns the
        authorization code (what the browser redirect would carry)."""
        client = self.clients.get(client_id)
        if client is None or client.tenant != tenant:
            raise PermissionError("access_denied: app not registered for tenant")
        if not frozenset(scopes) <= client.scopes:
            raise PermissionError("access_denied: scopes wider than the admin allowed")
        if redirect_uri not in client.redirect_uris:
            raise PermissionError("invalid redirect_uri")
        code = secrets.token_urlsafe(24)
        self._codes[code] = {
            "tenant": tenant,
            "user": user,
            "client": client_id,
            "scopes": frozenset(scopes),
            "redirect": redirect_uri,
            "challenge": code_challenge,
            "exp": self.now_s() + 60,
        }
        return code

    def revoke_user(self, tenant: str, user: str, client_id: str = "") -> int:
        """Withdraw a rep's consent at the IdP (their refresh tokens die)."""
        hit = 0
        for family in self._families.values():
            if (
                family.tenant == tenant
                and family.user == user
                and (not client_id or family.client_id == client_id)
                and not family.revoked
            ):
                family.revoked = True
                hit += 1
        return hit

    def rotate_nonce(self) -> str:
        self._nonce = secrets.token_urlsafe(12)
        return self._nonce

    @property
    def nonce(self) -> str:
        return self._nonce

    @property
    def jwks(self) -> dict[str, Any]:
        return {"keys": [self.key.public_jwk]}

    def is_active(self, jti: str) -> bool:
        family = self._jti_family.get(jti)
        if jti in self._revoked_jti:
            return False
        return family is None or not self._families[family].revoked

    # ---------- http surface ----------

    def transport(self) -> httpx.MockTransport:
        async def handler(request: httpx.Request) -> httpx.Response:
            form = dict(parse_qsl(request.content.decode())) if request.content else {}
            reply = self.handle(
                request.method,
                str(request.url),
                {k.lower(): v for k, v in request.headers.items()},
                form,
            )
            return httpx.Response(reply.status, json=reply.body, headers=reply.headers)

        return httpx.MockTransport(handler)

    def handle(
        self, method: str, url: str, headers: Mapping[str, str], form: Mapping[str, str]
    ) -> IdpResponse:
        path = urlsplit(url).path
        self.log.append((method, path))
        if method == "GET" and path == "/jwks":
            return IdpResponse(200, self.jwks)
        if method == "GET" and path == "/.well-known/oauth-authorization-server":
            return IdpResponse(
                200,
                {
                    "issuer": self.issuer,
                    "token_endpoint": f"{self.issuer}/token",
                    "jwks_uri": f"{self.issuer}/jwks",
                    "introspection_endpoint": f"{self.issuer}/introspect",
                    "revocation_endpoint": f"{self.issuer}/revoke",
                    "grant_types_supported": [
                        "authorization_code",
                        "refresh_token",
                        TOKEN_EXCHANGE,
                    ],
                    "dpop_signing_alg_values_supported": ["ES256"],
                    "code_challenge_methods_supported": ["S256"],
                    "authorization_details_types_supported": [RAR_TYPE],
                    "token_endpoint_auth_methods_supported": [
                        "client_secret_post",
                        "private_key_jwt",
                    ],
                },
            )
        if method != "POST":
            return _err(405, "invalid_request", "method not allowed")
        if self.fail_next is not None:
            status, error = self.fail_next
            self.fail_next = None
            return _err(status, error, "injected fault")
        if path == "/token":
            return self._token(url, headers, form)
        if path == "/introspect":
            return self._introspect(headers, form)
        if path == "/revoke":
            return self._revoke(url, headers, form)
        return _err(404, "invalid_request", "unknown endpoint")

    # ---------- client authentication and DPoP ----------

    def _authenticate(
        self, form: Mapping[str, str], audience: str
    ) -> RegisteredClient | IdpResponse:
        client = self.clients.get(form.get("client_id", ""))
        if client is None:
            return _err(401, "invalid_client", "unknown client")
        if client.jwk is not None:
            assertion = form.get("client_assertion", "")
            decoded = decode(assertion)
            if (
                form.get("client_assertion_type")
                != "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
                or decoded is None
                or not verify_es256(assertion, client.jwk)
            ):
                return _err(401, "invalid_client", "bad client assertion")
            claims = decoded[1]
            if not self._assertion_ok(claims, client.client_id, audience):
                return _err(401, "invalid_client", "bad client assertion")
        elif not client.secret or not hmac.compare_digest(
            client.secret, form.get("client_secret", "")
        ):
            return _err(401, "invalid_client", "bad client secret")
        return client

    def _assertion_ok(
        self, claims: Mapping[str, Any], issuer: str, audience: str
    ) -> bool:
        now = self.now_s()
        aud = claims.get("aud")
        auds = aud if isinstance(aud, list) else [aud]
        exp, iat, jti = claims.get("exp"), claims.get("iat"), claims.get("jti")
        return (
            claims.get("iss") == issuer
            and audience in auds
            and isinstance(exp, (int, float))
            and exp > now
            and isinstance(iat, (int, float))
            and abs(now - iat) <= 60
            and isinstance(jti, str)
            and self._assert_replay.check_and_add(jti, now)
        )

    def _dpop(
        self, url: str, headers: Mapping[str, str], client: RegisteredClient
    ) -> tuple[str, Optional[IdpResponse]]:
        """The proof's key thumbprint (empty: not DPoP), or an error."""
        proof = headers.get("dpop", "")
        nonce_header = {"DPoP-Nonce": self._nonce}
        if not proof:
            if client.dpop_required:
                return "", _err(400, "invalid_dpop_proof", "DPoP proof required")
            return "", None
        result = verify_proof(proof, method="POST", url=url, now_s=self.now_s())
        if not result.ok:
            return "", _err(400, "invalid_dpop_proof", result.why, headers=nonce_header)
        if self.require_dpop_nonce and result.nonce != self._nonce:
            return "", _err(
                400, "use_dpop_nonce", "nonce required", headers=nonce_header
            )
        if not self._replay.check_and_add(result.jti, self.now_s()):
            return "", _err(
                400, "invalid_dpop_proof", "proof replayed", headers=nonce_header
            )
        return result.jkt, None

    # ---------- /token ----------

    def _token(
        self, url: str, headers: Mapping[str, str], form: Mapping[str, str]
    ) -> IdpResponse:
        self.token_requests += 1
        client = self._authenticate(form, f"{self.issuer}/token")
        if isinstance(client, IdpResponse):
            return client
        jkt, failure = self._dpop(url, headers, client)
        if failure is not None:
            return failure
        grant = form.get("grant_type", "")
        if grant == "authorization_code":
            reply = self._code(client, form, jkt)
        elif grant == "refresh_token":
            reply = self._refresh_grant(client, form, jkt)
        elif grant == TOKEN_EXCHANGE:
            reply = self._exchange(client, form, jkt, url)
        else:
            reply = _err(400, "unsupported_grant_type", grant)
        reply.headers.setdefault("DPoP-Nonce", self._nonce)
        reply.headers["Cache-Control"] = "no-store"
        return reply

    def _issue(
        self,
        family: _Family,
        *,
        aud: str,
        scopes: frozenset[str],
        jkt: str,
        extra: Optional[dict[str, Any]] = None,
        ttl: Optional[int] = None,
    ) -> str:
        now = int(self.now_s())
        jti = secrets.token_hex(12)
        claims: dict[str, Any] = {
            "iss": self.issuer,
            "sub": family.user,
            "tenant": family.tenant,
            "aud": aud,
            "client_id": family.client_id,
            "scope": " ".join(sorted(scopes)),
            "iat": now,
            "exp": now + (ttl or self.access_ttl_s),
            "jti": jti,
            **(extra or {}),
        }
        if jkt:
            claims["cnf"] = {"jkt": jkt}
        self._jti_family[jti] = family.id
        return sign_es256(self.key, {"typ": "at+jwt", "kid": self.key.jkt}, claims)

    def _new_refresh(self, family: _Family) -> str:
        token = "rt_" + secrets.token_urlsafe(32)
        if family.refresh:
            family.used_refresh.add(family.refresh)
        family.refresh = token
        self._refresh[token] = family.id
        return token

    def _subject_response(
        self, family: _Family, jkt: str, scopes: frozenset[str]
    ) -> IdpResponse:
        subject = self._issue(
            family,
            aud=f"idp:subject:{family.client_id}",
            scopes=scopes,
            jkt=jkt,
            extra={"typ": "subject"},
        )
        return IdpResponse(
            200,
            {
                "access_token": subject,
                "token_type": "DPoP" if jkt else "Bearer",
                "expires_in": self.access_ttl_s,
                "refresh_token": self._new_refresh(family),
                "scope": " ".join(sorted(scopes)),
            },
        )

    def _code(
        self, client: RegisteredClient, form: Mapping[str, str], jkt: str
    ) -> IdpResponse:
        record = self._codes.pop(form.get("code", ""), None)
        if (
            record is None
            or record["client"] != client.client_id
            or record["exp"] < self.now_s()
            or record["redirect"] != form.get("redirect_uri")
        ):
            return _err(400, "invalid_grant", "bad code")
        verifier = form.get("code_verifier", "")
        if not verifier or sha256_b64u(verifier) != record["challenge"]:
            return _err(400, "invalid_grant", "PKCE verification failed")
        family = _Family(
            secrets.token_hex(8),
            record["tenant"],
            record["user"],
            client.client_id,
            record["scopes"],
            jkt=jkt,
        )
        self._families[family.id] = family
        return self._subject_response(family, jkt, family.scopes)

    def _refresh_grant(
        self, client: RegisteredClient, form: Mapping[str, str], jkt: str
    ) -> IdpResponse:
        token = form.get("refresh_token", "")
        family = self._families.get(self._refresh.get(token, ""))
        if family is None or family.client_id != client.client_id:
            return _err(400, "invalid_grant", "unknown refresh token")
        if token in family.used_refresh:
            family.revoked = True  # reuse: a stolen copy, kill the family
            return _err(400, "invalid_grant", "refresh token reuse detected")
        if family.revoked or token != family.refresh:
            return _err(400, "invalid_grant", "refresh token revoked")
        if family.jkt and family.jkt != jkt:
            return _err(400, "invalid_grant", "refresh token is bound to another key")
        wanted = frozenset(form.get("scope", "").split()) or family.scopes
        if not wanted <= family.scopes:
            return _err(400, "invalid_scope", "scope wider than consented")
        resource = form.get("resource", "")
        if resource:
            audience = client.resources.get(resource)
            if audience is None:
                return _err(400, "invalid_target", "resource not registered")
            access = self._issue(
                family,
                aud=audience,
                scopes=wanted,
                jkt=jkt,
                extra={"resource": resource},
            )
            return IdpResponse(
                200,
                {
                    "access_token": access,
                    "token_type": "DPoP" if jkt else "Bearer",
                    "expires_in": self.access_ttl_s,
                    "refresh_token": self._new_refresh(family),
                    "scope": " ".join(sorted(wanted)),
                },
            )
        return self._subject_response(family, jkt, wanted)

    def _exchange(
        self, client: RegisteredClient, form: Mapping[str, str], jkt: str, url: str
    ) -> IdpResponse:
        subject = form.get("subject_token", "")
        decoded = decode(subject)
        if (
            form.get("subject_token_type")
            != "urn:ietf:params:oauth:token-type:access_token"
            or decoded is None
            or not verify_es256(subject, self.key.jwk)
        ):
            return _err(400, "invalid_grant", "bad subject token")
        claims = decoded[1]
        family = self._families.get(self._jti_family.get(claims.get("jti", ""), ""))
        if (
            family is None
            or family.revoked
            or claims.get("jti") in self._revoked_jti
            or claims.get("exp", 0) <= self.now_s()
            or claims.get("aud") != f"idp:subject:{client.client_id}"
            or claims.get("client_id") != client.client_id
        ):
            return _err(400, "invalid_grant", "subject token is not valid")
        bound = claims.get("cnf", {}).get("jkt")
        if bound and bound != jkt:
            return _err(400, "invalid_grant", "subject token is bound to another key")
        act = self._actor(client, form.get("actor_token", ""), url)
        if isinstance(act, IdpResponse):
            return act
        resource = form.get("resource", "")
        audience = client.resources.get(resource)
        if not resource or audience is None:
            return _err(400, "invalid_target", "resource not registered")
        if form.get("audience") and form["audience"] != audience:
            return _err(400, "invalid_target", "audience does not match the resource")
        have = frozenset(str(claims.get("scope", "")).split()) & client.scopes
        wanted = frozenset(form.get("scope", "").split()) or have
        if not wanted <= have:
            return _err(400, "invalid_scope", "scope wider than the subject's")
        details = self._details(form.get("authorization_details", ""), resource, wanted)
        if isinstance(details, IdpResponse):
            return details
        extra: dict[str, Any] = {"act": act, "resource": resource}
        if details:
            extra["authorization_details"] = details
        access = self._issue(family, aud=audience, scopes=wanted, jkt=jkt, extra=extra)
        body: dict[str, Any] = {
            "access_token": access,
            "issued_token_type": "urn:ietf:params:oauth:token-type:access_token",
            "token_type": "DPoP" if jkt else "Bearer",
            "expires_in": self.access_ttl_s,
            "scope": " ".join(sorted(wanted)),
        }
        if details:
            body["authorization_details"] = details
        return IdpResponse(200, body)

    def _actor(
        self, client: RegisteredClient, token: str, url: str
    ) -> dict[str, Any] | IdpResponse:
        """Verify the broker-signed actor assertion; the ``act`` claim is built
        from it (RFC 8693 section 4.1)."""
        decoded = decode(token)
        if (
            decoded is None
            or client.actor_jwk is None
            or not verify_es256(token, client.actor_jwk)
            or not self._assertion_ok(
                decoded[1], client.client_id, f"{self.issuer}/token"
            )
        ):
            return _err(400, "invalid_request", "actor_token is not valid")
        c = decoded[1]
        act: dict[str, Any] = {"sub": c.get("agent") or c.get("sub")}
        if c.get("run_id"):
            act["run_id"] = c["run_id"]
        if c.get("chain"):
            act["chain"] = c["chain"]
        return act

    def _details(
        self, raw: str, resource: str, scopes: frozenset[str]
    ) -> list[dict[str, Any]] | IdpResponse:
        if not raw:
            return []
        try:
            details = json.loads(raw)
        except ValueError:
            details = None
        if not isinstance(details, list):
            return _err(400, "invalid_authorization_details", "not a JSON array")
        for item in details:
            if not isinstance(item, dict) or item.get("type") != RAR_TYPE:
                return _err(400, "invalid_authorization_details", "unknown type")
            if set(item.get("locations", [])) - {resource}:
                return _err(
                    400, "invalid_authorization_details", "location outside resource"
                )
            if not set(item.get("scopes", [])) <= scopes:
                return _err(400, "invalid_authorization_details", "scope outside token")
        return details

    # ---------- /introspect, /revoke ----------

    def _introspect(
        self, headers: Mapping[str, str], form: Mapping[str, str]
    ) -> IdpResponse:
        client = self._authenticate(form, f"{self.issuer}/token")
        if isinstance(client, IdpResponse):
            return client
        token = form.get("token", "")
        family = self._families.get(self._refresh.get(token, ""))
        if family is not None:
            live = not family.revoked and token == family.refresh
            return IdpResponse(
                200,
                {"active": live, "client_id": family.client_id, "sub": family.user}
                if live
                else {"active": False},
            )
        decoded = decode(token)
        if (
            decoded is None
            or not verify_es256(token, self.key.jwk)
            or decoded[1].get("exp", 0) <= self.now_s()
            or not self.is_active(decoded[1].get("jti", ""))
        ):
            return IdpResponse(200, {"active": False})
        return IdpResponse(200, {"active": True, **decoded[1]})

    def _revoke(
        self, url: str, headers: Mapping[str, str], form: Mapping[str, str]
    ) -> IdpResponse:
        client = self._authenticate(form, f"{self.issuer}/token")
        if isinstance(client, IdpResponse):
            return client
        token = form.get("token", "")
        family = self._families.get(self._refresh.get(token, ""))
        if family is not None and family.client_id == client.client_id:
            family.revoked = True
        else:
            decoded = decode(token)
            if decoded and decoded[1].get("client_id") == client.client_id:
                self._revoked_jti.add(decoded[1].get("jti", ""))
        return IdpResponse(200, {})  # RFC 7009: 200 whether or not it existed


def _err(
    status: int,
    error: str,
    description: str = "",
    headers: Optional[dict[str, str]] = None,
) -> IdpResponse:
    return IdpResponse(
        status,
        {"error": error, "error_description": description},
        dict(headers or {}),
    )


class ResourceVerifier:
    """The protected-resource side: what a system that accepts these tokens
    checks. Returns the claims, or ``(status, error, www_authenticate)``."""

    def __init__(
        self,
        idp: LocalIdp,
        *,
        audience: str,
        now_s: Callable[[], float],
        require_nonce: bool = False,
        check_revocation: bool = True,
    ) -> None:
        self.idp = idp
        self.audience = audience
        self.now_s = now_s
        self.require_nonce = require_nonce
        self.check_revocation = check_revocation
        self.nonce = secrets.token_urlsafe(12)
        self._replay = ReplayCache()

    def verify(
        self, headers: Mapping[str, str], method: str, url: str
    ) -> tuple[Optional[dict[str, Any]], tuple[int, str, str]]:
        auth = headers.get("authorization", "")
        scheme, _, token = auth.partition(" ")
        decoded = decode(token)
        bad = (401, "invalid_token", f'{scheme or "Bearer"} error="invalid_token"')
        if (
            scheme.lower() not in ("bearer", "dpop")
            or decoded is None
            or not verify_es256(token, self.idp.key.jwk)
        ):
            return None, bad
        claims = decoded[1]
        if claims.get("aud") != self.audience or claims.get("exp", 0) <= self.now_s():
            return None, bad
        if claims.get("iss") != self.idp.issuer:
            return None, bad
        if self.check_revocation and not self.idp.is_active(claims.get("jti", "")):
            return None, bad
        jkt = claims.get("cnf", {}).get("jkt")
        if jkt or scheme.lower() == "dpop":
            if scheme.lower() != "dpop" or not jkt:
                return None, bad  # a bound token must not be used as Bearer
            proof = headers.get("dpop", "")
            result = verify_proof(
                proof,
                method=method,
                url=url,
                now_s=self.now_s(),
                access_token=token,
                expected_jkt=jkt,
            )
            if not result.ok:
                return None, (
                    401,
                    "invalid_dpop_proof",
                    'DPoP error="invalid_dpop_proof"',
                )
            if self.require_nonce and result.nonce != self.nonce:
                return None, (401, "use_dpop_nonce", 'DPoP error="use_dpop_nonce"')
            if not self._replay.check_and_add(result.jti, self.now_s()):
                return None, (
                    401,
                    "invalid_dpop_proof",
                    'DPoP error="invalid_dpop_proof"',
                )
        return claims, (200, "", "")


__all__ = [
    "IdpResponse",
    "LocalIdp",
    "RegisteredClient",
    "ResourceVerifier",
]
