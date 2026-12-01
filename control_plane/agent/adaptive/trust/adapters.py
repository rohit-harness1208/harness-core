"""Adapters of the trust ports: secrets, DNS, HTTP, the audit trail, identity.

- ``StaticSecrets``: credentials held in memory (values only the broker reads).
- ``SystemResolver`` / ``StaticResolver``: the broker resolves, vets and pins.
- ``HttpxUpstream``: connects to the address the broker vetted (the name is
  sent as ``Host`` and TLS SNI, so certificates still verify against it), never
  follows redirects and caps the reply while streaming.
- ``StoreAudit``: ``BrokerIntent`` and friends go into the scope's event log.
- ``MockIdp`` + ``MockOboExchanger``: a dev stand-in for an identity provider
  (signed delegated tokens carrying the caller AND the acting agent, an
  audience, scopes and an expiry; revocation). Not a real IdP: the real one is
  an adapter of ``OboExchanger`` (harness-next's Keycloak shape).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import socket
from typing import Any, Mapping, Optional
from urllib.parse import urlencode

import httpx

from control_plane.agent.adaptive.domain.events import Actor, EventBody
from control_plane.agent.adaptive.domain.io import split_host
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.ports import Clock, IdGen, ToolStore
from control_plane.agent.adaptive.recorder import Recorder
from control_plane.agent.adaptive.trust.ports import (
    AuditSink,
    CredentialSpec,
    DelegatedToken,
    OboExchanger,
    Principal,
    Resolver,
    SecretSource,
    Upstream,
    UpstreamError,
    UpstreamRequest,
    UpstreamResponse,
)


class StaticSecrets(SecretSource):
    def __init__(self) -> None:
        self._specs: dict[str, CredentialSpec] = {}
        self._values: dict[str, str] = {}

    def add(self, spec: CredentialSpec, value: str = "") -> StaticSecrets:
        self._specs[spec.name] = spec
        if value:
            self._values[spec.name] = value
        return self

    def spec(self, name: str) -> Optional[CredentialSpec]:
        return self._specs.get(name)

    def value(self, name: str) -> Optional[str]:
        return self._values.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def all_values(self) -> tuple[str, ...]:
        return tuple(self._values.values())


class SystemResolver(Resolver):
    async def resolve(self, host: str, port: Optional[int]) -> tuple[str, ...]:
        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
        seen: dict[str, None] = {}
        for info in infos:
            seen[info[4][0]] = None
        return tuple(seen)


class StaticResolver(Resolver):
    """A fixed name -> addresses table (tests; also how a deployment pins a
    local system)."""

    def __init__(self, table: Mapping[str, tuple[str, ...]]) -> None:
        self.table = dict(table)

    async def resolve(self, host: str, port: Optional[int]) -> tuple[str, ...]:
        return tuple(self.table.get(host, ()))


class HttpxUpstream(Upstream):
    #: https by default; ``PlainHttpUpstream`` (local systems, tests) is http.
    tls: bool = True

    async def send(self, request: UpstreamRequest, address: str) -> UpstreamResponse:
        name, port = split_host(request.host)
        scheme = "https" if self.tls else "http"
        netloc = f"[{address}]" if ":" in address else address
        url = f"{scheme}://{netloc}:{port or (443 if self.tls else 80)}{request.path}"
        if request.query:
            url += "?" + urlencode(dict(request.query))
        headers = {**request.headers, "Host": request.host}
        content: Optional[bytes] = None
        if request.body is not None:
            content = json.dumps(request.body, ensure_ascii=False).encode()
            headers.setdefault("Content-Type", "application/json")
        try:
            async with httpx.AsyncClient(
                follow_redirects=False,
                timeout=httpx.Timeout(request.timeout_s),
                trust_env=False,
            ) as client:
                async with client.stream(
                    request.method,
                    url,
                    headers=headers,
                    content=content,
                    extensions={"sni_hostname": name},
                ) as response:
                    chunks: list[bytes] = []
                    size = 0
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > request.max_response_bytes:
                            raise UpstreamError("response too large", sent=True)
                        chunks.append(chunk)
                    raw = b"".join(chunks)
                    status, reply_headers = response.status_code, dict(response.headers)
        except UpstreamError:
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as error:
            raise UpstreamError(type(error).__name__, sent=False) from None
        except httpx.HTTPError as error:
            # the request may have reached the server: a lost reply, not a refusal
            raise UpstreamError(type(error).__name__, sent=True) from None
        return UpstreamResponse(status, reply_headers, _parse_body(raw, reply_headers))


class PlainHttpUpstream(HttpxUpstream):
    """Plain ``http`` to the vetted address (a local mock system in tests and
    development). Production uses ``HttpxUpstream`` over TLS."""

    tls = False


def _parse_body(raw: bytes, headers: Mapping[str, str]) -> Any:
    text = raw.decode("utf-8", "replace")
    if not text:
        return None
    if "json" in headers.get("content-type", "").lower():
        try:
            return json.loads(text)
        except ValueError:
            pass
    return text


class StoreAudit(AuditSink):
    """Audit records go to the scope's log through a ``Recorder`` per scope
    (held events retry with the next append; the log is idempotent by id)."""

    def __init__(self, store: ToolStore, ids: IdGen) -> None:
        self.store = store
        self.ids = ids
        self._recorders: dict[tuple[str, str], Recorder] = {}

    def _recorder(self, scope: Scope, actor: Actor) -> Recorder:
        key = (scope.key, actor.run_id or "")
        if key not in self._recorders:
            self._recorders[key] = Recorder(self.store, scope, actor, self.ids)
        return self._recorders[key]

    async def intend(self, scope: Scope, actor: Actor, body: EventBody) -> None:
        await self._recorder(scope, actor).intend(body)

    async def record(self, scope: Scope, actor: Actor, body: EventBody) -> None:
        await self._recorder(scope, actor).record(body)


# ---------- dev identity provider ----------


class OboRefused(Exception):
    """The IdP refused (revoked, expired, widened): the caller must re-consent."""


class MockIdp:
    """Issues and verifies HMAC-signed delegated tokens. Claims: ``sub`` (the
    caller), ``act`` (the acting agent and run), ``aud``, ``scope``, ``exp``
    (monotonic), ``jti``. A token can be revoked; grants limit what can be asked."""

    def __init__(
        self,
        clock: Clock,
        ids: IdGen,
        key: bytes = b"mock-idp-key",
        ttl_ms: int = 120_000,
    ) -> None:
        self.clock = clock
        self.ids = ids
        self._key = key
        self.ttl_ms = ttl_ms
        self._revoked: set[str] = set()
        #: sub -> audiences/scopes the user consented to
        self._grants: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
        self.issued = 0

    def grant(self, user: str, audiences: set[str], scopes: set[str]) -> None:
        self._grants[user] = (frozenset(audiences), frozenset(scopes))

    def revoke_user(self, user: str) -> None:
        self._grants.pop(user, None)

    def issue(
        self, sub: str, act: Actor, audience: str, scopes: tuple[str, ...]
    ) -> DelegatedToken:
        grant = self._grants.get(sub)
        if grant is None or audience not in grant[0] or not set(scopes) <= grant[1]:
            raise OboRefused("invalid_grant")  # also: widening is refused
        claims = {
            "sub": sub,
            "act": {"agent": act.agent, "run": act.run_id},
            "aud": audience,
            "scope": list(scopes),
            "exp": self.clock.monotonic_ms() + self.ttl_ms,
            "jti": self.ids.new_id(),
        }
        body = base64.urlsafe_b64encode(
            json.dumps(claims, sort_keys=True).encode()
        ).decode()
        signature = hmac.new(self._key, body.encode(), hashlib.sha256).hexdigest()
        self.issued += 1
        return DelegatedToken(f"{body}.{signature}", claims["exp"], tuple(scopes))

    def verify(self, token: str, audience: str) -> dict[str, Any]:
        try:
            body, signature = token.rsplit(".", 1)
            expected = hmac.new(self._key, body.encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(signature, expected):
                raise OboRefused("bad signature")
            claims = json.loads(base64.urlsafe_b64decode(body.encode()))
        except (ValueError, OboRefused) as error:
            raise OboRefused(str(error) or "malformed") from None
        if claims["jti"] in self._revoked:
            raise OboRefused("revoked")
        if claims["exp"] < self.clock.monotonic_ms():
            raise OboRefused("expired")
        if claims["aud"] != audience:
            raise OboRefused("wrong audience")
        if claims["sub"] not in self._grants:
            raise OboRefused("consent withdrawn")
        return claims

    def revoke(self, token: str) -> None:
        body = token.rsplit(".", 1)[0]
        self._revoked.add(json.loads(base64.urlsafe_b64decode(body.encode()))["jti"])


class MockOboExchanger(OboExchanger):
    def __init__(self, idp: MockIdp) -> None:
        self.idp = idp

    async def exchange(
        self,
        principal: Principal,
        actor: Actor,
        *,
        audience: str,
        scopes: tuple[str, ...],
    ) -> DelegatedToken:
        try:
            return self.idp.issue(principal.user, actor, audience, scopes)
        except OboRefused:
            raise


__all__ = [
    "HttpxUpstream",
    "MockIdp",
    "MockOboExchanger",
    "OboRefused",
    "PlainHttpUpstream",
    "StaticResolver",
    "StaticSecrets",
    "StoreAudit",
    "SystemResolver",
]
