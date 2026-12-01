"""The identity-provider port and its standards-based adapter.

``IdentityProvider`` is what the broker needs from an IdP; ``IdpClient`` is the
adapter for any RFC-conformant authorization server (Entra, Okta, Keycloak, the
local test IdP): OAuth 2.0 Token Exchange (RFC 8693) with ``resource`` (RFC
8707) binding, audience and scope attenuation, an ``act`` actor assertion,
authorization details (RAR, RFC 9396), DPoP (RFC 9449), refresh with rotation,
authorization code with PKCE (RFC 7636), revocation (RFC 7009), and
``private_key_jwt`` or ``client_secret_post`` client authentication.

Errors are mapped to what the broker acts on (``IdpError.kind``):

- ``needs_reconsent``: ``invalid_grant``, ``invalid_token``,
  ``interaction_required``, ``consent_required``, ``login_required``. The grant
  is dead: drop tokens, cascade, ask the rep again, never fall back.
- ``revoked``: ``access_denied``, ``unauthorized_client`` (the registration or
  the rep's access was withdrawn at the IdP).
- ``invalid_target`` / ``invalid_scope``: the request was wider than allowed.
- ``unavailable``: network, 5xx, ``temporarily_unavailable``, ``slow_down``:
  retryable, the grant is NOT dead.
- ``denied``: anything else (``invalid_client`` and the like).
"""

from __future__ import annotations

import dataclasses
import json
import uuid
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, Sequence

import httpx

from control_plane.agent.adaptive.trust.obo.dpop import DpopSigner
from control_plane.agent.adaptive.trust.obo.jose import SigningKey, sign_es256
from control_plane.agent.adaptive.trust.obo.types import OboActor

TOKEN_EXCHANGE = "urn:ietf:params:oauth:grant-type:token-exchange"
ACCESS_TOKEN_TYPE = "urn:ietf:params:oauth:token-type:access_token"
JWT_BEARER_ASSERTION = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"

_NEEDS_RECONSENT = {
    "invalid_grant",
    "invalid_token",
    "interaction_required",
    "consent_required",
    "login_required",
}
_REVOKED = {"access_denied", "unauthorized_client"}
_UNAVAILABLE = {"temporarily_unavailable", "slow_down", "server_error"}


@dataclasses.dataclass(frozen=True)
class IdpToken:
    access_token: str = dataclasses.field(repr=False)
    token_type: str = "Bearer"
    expires_in: int = 300
    refresh_token: str = dataclasses.field(default="", repr=False)
    scope: str = ""
    authorization_details: tuple[dict[str, Any], ...] = ()


class IdpError(Exception):
    def __init__(
        self,
        error: str,
        description: str = "",
        status: int = 0,
        kind: str = "denied",
    ) -> None:
        super().__init__(f"{error}: {description}" if description else error)
        self.error = error
        self.description = description
        self.status = status
        self.kind = kind
        #: vendor extras some IdPs return (Entra: a claims challenge and the
        #: AADSTS ``error_codes``); empty for the rest
        self.claims = ""
        self.codes: tuple[int, ...] = ()

    @property
    def grant_dead(self) -> bool:
        return self.kind in ("needs_reconsent", "revoked")


def classify(error: str, status: int) -> str:
    if error in _NEEDS_RECONSENT:
        return "needs_reconsent"
    if error in _REVOKED:
        return "revoked"
    if error == "invalid_target":
        return "invalid_target"
    if error == "invalid_scope":
        return "invalid_scope"
    if error in _UNAVAILABLE or status >= 500 or status in (0, 429):
        return "unavailable"
    return "denied"


class IdentityProvider(ABC):
    """What the broker needs from an identity provider."""

    @abstractmethod
    async def exchange(
        self,
        *,
        subject_token: str,
        actor: OboActor,
        resource: str,
        audience: str = "",
        scopes: Sequence[str] = (),
        authorization_details: Optional[Sequence[dict[str, Any]]] = None,
    ) -> IdpToken: ...

    @abstractmethod
    async def refresh(
        self,
        *,
        refresh_token: str,
        resource: str = "",
        scopes: Sequence[str] = (),
    ) -> IdpToken: ...

    @abstractmethod
    async def exchange_code(
        self, *, code: str, redirect_uri: str, code_verifier: str
    ) -> IdpToken: ...

    @abstractmethod
    async def revoke(self, token: str, hint: str = "refresh_token") -> bool: ...

    @property
    @abstractmethod
    def dpop(self) -> Optional[DpopSigner]: ...


class IdpClient(IdentityProvider):
    def __init__(
        self,
        *,
        token_endpoint: str,
        client_id: str,
        now_s: Callable[[], float],
        client_secret: str = "",
        client_key: Optional[SigningKey] = None,
        actor_key: Optional[SigningKey] = None,
        revocation_endpoint: str = "",
        assertion_audience: str = "",
        dpop: Optional[DpopSigner] = None,
        http: Optional[httpx.AsyncClient] = None,
        timeout_s: float = 10.0,
    ) -> None:
        self.token_endpoint = token_endpoint
        self.client_id = client_id
        self.now_s = now_s
        self._secret = client_secret
        self._client_key = client_key
        #: signs the actor assertion; its public JWK is registered at the IdP
        self.actor_key = actor_key or SigningKey()
        self.revocation_endpoint = revocation_endpoint
        self.assertion_audience = assertion_audience or token_endpoint
        self._dpop = dpop
        self._http = http
        self.timeout_s = timeout_s

    @property
    def dpop(self) -> Optional[DpopSigner]:
        return self._dpop

    def __repr__(self) -> str:  # never show the secret
        return f"IdpClient({self.client_id!r}, {self.token_endpoint!r})"

    # ---------- assertions ----------

    def _assertion(
        self, key: SigningKey, sub: str, extra: Optional[dict[str, Any]] = None
    ) -> str:
        iat = int(self.now_s())
        claims = {
            "iss": self.client_id,
            "sub": sub,
            "aud": self.assertion_audience,
            "iat": iat,
            "exp": iat + 60,
            "jti": uuid.uuid4().hex,
            **(extra or {}),
        }
        return sign_es256(key, {"typ": "JWT", "kid": key.jkt}, claims)

    def actor_token(self, actor: OboActor) -> str:
        """The broker (never the agent) signs who is acting (RFC 8693
        ``actor_token``); the IdP turns it into the ``act`` claim."""
        extra: dict[str, Any] = {"agent": actor.agent, "run_id": actor.run_id}
        if actor.chain:
            extra["chain"] = list(actor.chain)
        return self._assertion(self.actor_key, actor.agent, extra)

    def _auth_headers(self) -> dict[str, str]:
        """Client authentication carried in a header (HTTP Basic), for adapters
        whose IdP wants it there. The base adapter authenticates in the body."""
        return {}

    def _client_auth(self, form: dict[str, str]) -> None:
        form["client_id"] = self.client_id
        if self._client_key is not None:
            form["client_assertion_type"] = JWT_BEARER_ASSERTION
            form["client_assertion"] = self._assertion(self._client_key, self.client_id)
        elif self._secret:
            form["client_secret"] = self._secret

    # ---------- transport ----------

    async def _send(self, endpoint: str, fields: dict[str, str]) -> httpx.Response:
        async def go() -> httpx.Response:
            # a fresh client assertion (new jti) on every attempt: a retry after
            # use_dpop_nonce must not look like a replay
            form = dict(fields)
            self._client_auth(form)
            headers = {"Accept": "application/json", **self._auth_headers()}
            if self._dpop:
                headers["DPoP"] = self._dpop.proof("POST", endpoint, now_s=self.now_s())
            if self._http is not None:
                return await self._http.post(
                    endpoint, data=form, headers=headers, timeout=self.timeout_s
                )
            async with httpx.AsyncClient(trust_env=False) as client:
                return await client.post(
                    endpoint, data=form, headers=headers, timeout=self.timeout_s
                )

        try:
            response = await go()
            if self._dpop:
                self._dpop.remember_nonce(endpoint, response.headers.get("dpop-nonce"))
                if (
                    response.status_code in (400, 401)
                    and response.headers.get("dpop-nonce")
                    and _error_of(response) == "use_dpop_nonce"
                ):
                    response = await go()  # RFC 9449 section 8: retry once
            return response
        except httpx.HTTPError as error:
            raise IdpError(
                "temporarily_unavailable", type(error).__name__, 0, "unavailable"
            ) from None

    async def _token(self, body: dict[str, Optional[str]]) -> IdpToken:
        form = {k: v for k, v in body.items() if v}
        response = await self._send(self.token_endpoint, form)
        data = _json_of(response)
        token = data.get("access_token")
        if response.is_success and isinstance(token, str):
            details = data.get("authorization_details")
            return IdpToken(
                access_token=token,
                token_type=str(data.get("token_type") or "Bearer"),
                expires_in=int(data.get("expires_in") or 300),
                refresh_token=str(data.get("refresh_token") or ""),
                scope=str(data.get("scope") or ""),
                authorization_details=tuple(details)
                if isinstance(details, list)
                else (),
            )
        error = str(data.get("error") or f"http_{response.status_code}")
        failure = IdpError(
            error,
            str(data.get("error_description") or ""),
            response.status_code,
            self._classify(error, response.status_code, data),
        )
        failure.claims = str(data.get("claims") or "")
        codes = data.get("error_codes")
        failure.codes = (
            tuple(c for c in codes if isinstance(c, int))
            if isinstance(codes, list)
            else ()
        )
        raise failure

    def _classify(self, error: str, status: int, data: dict[str, Any]) -> str:
        return classify(error, status)

    # ---------- operations ----------

    async def exchange(
        self,
        *,
        subject_token: str,
        actor: OboActor,
        resource: str,
        audience: str = "",
        scopes: Sequence[str] = (),
        authorization_details: Optional[Sequence[dict[str, Any]]] = None,
    ) -> IdpToken:
        return await self._token(
            {
                "grant_type": TOKEN_EXCHANGE,
                "subject_token": subject_token,
                "subject_token_type": ACCESS_TOKEN_TYPE,
                "actor_token": self.actor_token(actor),
                "actor_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "requested_token_type": ACCESS_TOKEN_TYPE,
                "resource": resource,
                "audience": audience,
                "scope": " ".join(scopes),
                "authorization_details": json.dumps(list(authorization_details))
                if authorization_details
                else "",
            }
        )

    async def refresh(
        self,
        *,
        refresh_token: str,
        resource: str = "",
        scopes: Sequence[str] = (),
    ) -> IdpToken:
        return await self._token(
            {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "resource": resource,
                "scope": " ".join(scopes),
            }
        )

    async def exchange_code(
        self, *, code: str, redirect_uri: str, code_verifier: str
    ) -> IdpToken:
        return await self._token(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
            }
        )

    async def revoke(self, token: str, hint: str = "refresh_token") -> bool:
        """RFC 7009. True when the IdP accepted; never raises."""
        if not self.revocation_endpoint:
            return False
        form = {"token": token, "token_type_hint": hint}
        try:
            response = await self._send(self.revocation_endpoint, form)
        except IdpError:
            return False
        return response.is_success


def _json_of(response: httpx.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _error_of(response: httpx.Response) -> str:
    return str(_json_of(response).get("error") or "")


__all__ = [
    "ACCESS_TOKEN_TYPE",
    "IdentityProvider",
    "IdpClient",
    "IdpError",
    "IdpToken",
    "TOKEN_EXCHANGE",
    "classify",
]
