"""The credential broker: the only place a secret meets a network.

A tool names a credential and a host; the broker, outside the sandbox and at
the network layer, adds the secret for allowlisted hosts only. Neither the model
nor the sandbox ever holds a value (a canary scan in the tests proves zero
occurrences across events, tool code, sandbox files and every reply).

Every call, in this order (ported from harness-next ``broker.ts``; any refusal
returns ``sent=False`` and nothing leaves the host):

1. the host is on the deployment allowlist and on the credential's own list,
2. a per-tenant/host rate limit (token bucket on the monotonic clock) and a
   bound on calls in flight,
3. SSRF: the name is resolved HERE, every address must be public (unless the
   deployment explicitly allows private ones, for tests and local systems), and
   the connection goes to that vetted address, not to the name again,
4. the credential (or an on-behalf-of token for the caller) is injected into
   the header the credential declares; the tool can never set auth headers,
5. ``BrokerIntent`` is appended to the log BEFORE sending; if the append fails
   the request is not sent (fail closed),
6. redirects are never followed, the reply is size-capped, and every secret
   value is scrubbed from it before it goes anywhere.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
from typing import Any, Mapping, Optional
from urllib.parse import urlencode

from control_plane.agent.adaptive.domain.events import Actor, BrokerIntent
from control_plane.agent.adaptive.domain.io import private_address, split_host
from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.adaptive.ports import (
    BrokerRequest,
    BrokerResponse,
    CallContext,
    Clock,
    CredentialBroker,
    Scrubber,
)
from control_plane.agent.adaptive.system import ExactValueScrubber
from control_plane.agent.adaptive.trust.ports import (
    AuditSink,
    OboExchanger,
    Principal,
    Resolver,
    SecretSource,
    Upstream,
    UpstreamError,
    UpstreamRequest,
)

USER_AGENT = "harness-adaptive-broker/1"


@dataclasses.dataclass(frozen=True)
class BrokerPolicy:
    """Deployment-wide limits (data; every default is the strict one)."""

    allowed_hosts: frozenset[str] = frozenset()
    #: True only for local development and tests (a mock system on loopback).
    allow_private: bool = False
    rate_per_minute: int = 60
    burst: int = 10
    max_in_flight: int = 8
    timeout_s: float = 10.0
    max_response_bytes: int = 1_000_000


class RateLimiter:
    """A token bucket per key on the monotonic clock."""

    def __init__(self, clock: Clock, per_minute: int, burst: int) -> None:
        self.clock = clock
        self.rate = per_minute / 60_000.0  # tokens per ms
        self.burst = float(burst)
        self._state: dict[str, tuple[float, int]] = {}

    def take(self, key: str) -> Optional[int]:
        """None when allowed; else ms until a token is available."""
        now = self.clock.monotonic_ms()
        tokens, at = self._state.get(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - at) * self.rate)
        if tokens >= 1.0:
            self._state[key] = (tokens - 1.0, now)
            return None
        self._state[key] = (tokens, now)
        return int((1.0 - tokens) / self.rate) + 1


class HostBroker(CredentialBroker):
    def __init__(
        self,
        *,
        secrets: SecretSource,
        upstream: Upstream,
        resolver: Resolver,
        audit: AuditSink,
        clock: Clock,
        policy: BrokerPolicy = BrokerPolicy(),
        obo: Optional[OboExchanger] = None,
        extra_scrub: tuple[str, ...] = (),
    ) -> None:
        self.secrets = secrets
        self.upstream = upstream
        self.resolver = resolver
        self.audit = audit
        self.clock = clock
        self.policy = policy
        self.obo = obo
        self.limiter = RateLimiter(clock, policy.rate_per_minute, policy.burst)
        self._slots = asyncio.Semaphore(policy.max_in_flight)
        self._extra_scrub = extra_scrub
        #: Tokens minted on behalf of callers (scrubbed like secrets).
        self._minted: list[str] = []

    # ---------- the call ----------

    async def call(self, request: BrokerRequest, ctx: CallContext) -> BrokerResponse:
        refusal = await self._vet(request, ctx)
        if isinstance(refusal, BrokerResponse):
            return refusal
        address, spec = refusal
        try:
            headers, token, call_ref = await self._headers(request, ctx, spec)
        except _Refused as refused:
            return refused.response
        upstream_request = UpstreamRequest(
            host=request.connector,
            method=request.method.upper(),
            path=request.path,
            query=dict(request.query),
            headers=headers,
            body=request.body,
            timeout_s=self.policy.timeout_s,
            max_response_bytes=self.policy.max_response_bytes,
        )
        intent = BrokerIntent(
            call_id=ctx.call_id,
            tool=ctx.tool,
            hash=ctx.version_hash,
            host=request.connector,
            method=request.method.upper(),
            path=request.path,
            op=request.op,
            op_class="write" if request.write else "read",
            request_hash=hashlib.sha256(
                canonical_json(
                    {
                        "h": request.connector,
                        "m": request.method.upper(),
                        "p": request.path,
                        "q": dict(request.query),
                        "b": request.body,
                    }
                ).encode()
            ).hexdigest(),
            idempotency_key=ctx.idempotency_key or "",
            principal=ctx.principal or "",
            actor=ctx.actor.agent if ctx.actor else "",
        )
        actor = ctx.actor or Actor("adaptive", ctx.run_id)
        try:
            await self.audit.intend(ctx.scope, actor, intent)
        except Exception:
            return BrokerResponse(
                0,
                {
                    "error": "audit_unavailable",
                    "message": "the call could not be recorded",
                },
                sent=False,
                error="audit_unavailable",
            )
        scrubber = self._scrubber(token)
        async with self._slots:
            retried = False
            while True:
                try:
                    reply = await self.upstream.send(upstream_request, address)
                except UpstreamError as error:
                    await self._finish(call_ref, "error", "lost")
                    return BrokerResponse(
                        0,
                        {"error": "lost" if error.sent else "not_sent"},
                        sent=error.sent,
                        error="lost" if error.sent else "not_sent",
                    )
                except Exception:  # an adapter bug is treated as "may have left"
                    await self._finish(call_ref, "error", "lost")
                    return BrokerResponse(0, {"error": "lost"}, sent=True, error="lost")
                if not (call_ref and reply.status == 401 and self.obo is not None):
                    break
                # 401 for a token we injected: the request was not processed, so
                # one retry with fresh credentials is safe (a DPoP nonce, or a
                # stale cached token); a second 401 ends in needs_reconsent.
                again = await self.obo.report(
                    Principal(ctx.principal or "", ctx.scope.tenant_id),
                    audience=spec.audience or request.connector,
                    url=self._obo_url(request),
                    status=401,
                    headers=reply.headers,
                    final=retried,
                )
                await self._finish(call_ref, "error", "http 401")
                if not again or retried:
                    call_ref = ""
                    break
                retried = True
                try:
                    headers, token, call_ref = await self._headers(request, ctx, spec)
                except _Refused as refused:
                    return refused.response
                scrubber = self._scrubber(token)
                upstream_request = dataclasses.replace(
                    upstream_request, headers=headers
                )
        await self._finish(
            call_ref,
            "applied" if 200 <= reply.status < 300 else "error",
            f"http {reply.status}",
        )
        if 300 <= reply.status < 400:
            return BrokerResponse(
                reply.status,
                {"error": "redirect_refused", "message": "redirects are not followed"},
                error="redirect_refused",
            )
        return BrokerResponse(reply.status, _scrub_json(reply.body, scrubber))

    # ---------- steps ----------

    async def _vet(
        self, request: BrokerRequest, ctx: CallContext
    ) -> BrokerResponse | tuple[str, Any]:
        host = request.connector
        if host not in self.policy.allowed_hosts:
            return _refuse("host_not_allowed", f"host {host!r} is not allowlisted")
        spec = None
        if request.credential:
            spec = self.secrets.spec(request.credential)
            if spec is None or host not in spec.hosts:
                return _refuse(
                    "credential_not_allowed",
                    f"credential {request.credential!r} may not be sent to {host!r}",
                )
        wait = self.limiter.take(f"{ctx.scope.tenant_id}|{host}")
        if wait is not None:
            return BrokerResponse(
                0,
                {"error": "rate_limited", "retry_after_ms": wait},
                sent=False,
                error="rate_limited",
            )
        name, port = split_host(host)
        try:
            addresses = await self.resolver.resolve(name, port)
        except Exception:
            return _refuse("unresolvable", f"host {name!r} did not resolve")
        if not addresses:
            return _refuse("unresolvable", f"host {name!r} did not resolve")
        if not self.policy.allow_private:
            bad = [a for a in addresses if private_address(a)]
            if bad:  # every address counts: a mixed answer is a rebinding attempt
                return _refuse(
                    "ssrf_blocked", f"host {name!r} resolves to a private address"
                )
        return addresses[0], spec

    def _obo_url(self, request: BrokerRequest) -> str:
        scheme = "https" if getattr(self.upstream, "tls", True) else "http"
        url = f"{scheme}://{request.connector}{request.path}"
        if request.query:
            url += "?" + urlencode(dict(request.query))
        return url

    async def _finish(self, call_ref: str, outcome: str, detail: str) -> None:
        if call_ref and self.obo is not None:
            try:
                await self.obo.finish(call_ref, outcome, detail)
            except Exception:
                pass  # recording the result never changes the call's outcome

    async def _headers(self, request, ctx, spec) -> tuple[dict[str, str], str, str]:
        # the host's User-Agent wins whatever the case the tool wrote it in
        headers = {
            str(k): str(v)
            for k, v in request.headers.items()
            if str(k).lower() != "user-agent"
        }
        headers["User-Agent"] = USER_AGENT
        if not any(k.lower() == "accept" for k in headers):
            headers["Accept"] = "application/json"
        token = ""
        call_ref = ""
        if spec is not None:
            if spec.obo:
                if self.obo is None or not ctx.principal:
                    raise _Refused(
                        _refuse(
                            "obo_unavailable",
                            "this credential needs a delegated identity",
                        )
                    )
                try:
                    delegated = await self.obo.exchange_for_call(
                        Principal(ctx.principal, ctx.scope.tenant_id),
                        ctx.actor or Actor("adaptive", ctx.run_id),
                        audience=spec.audience or request.connector,
                        method=request.method.upper(),
                        url=self._obo_url(request),
                        body=request.body,
                    )
                except Exception as error:
                    # invalid_grant: re-consent; never fall back to another
                    # identity. An adapter's stable code (revoked, grant_unknown,
                    # host_not_allowed ...) is returned as is.
                    code = getattr(error, "code", None)
                    if not isinstance(code, str) or code == "attenuation":
                        code = "needs_reconsent"
                    raise _Refused(
                        _refuse(code, "the caller must re-authorise access")
                    ) from None
                token = delegated.value
                call_ref = delegated.call_ref
                self._minted.append(token)
                if delegated.headers:
                    headers.update(delegated.headers)
                    if request.write and ctx.idempotency_key:
                        headers["Idempotency-Key"] = ctx.idempotency_key
                    return headers, token, call_ref
            else:
                token = self.secrets.value(spec.name) or ""
                if not token:
                    raise _Refused(
                        _refuse("credential_missing", "no value for credential")
                    )
            # a tool header that differs only in case would travel beside the
            # credential's (two values, the server may read the tool's)
            for key in [k for k in headers if k.lower() == spec.header.lower()]:
                del headers[key]
            headers[spec.header] = f"{spec.scheme} {token}".strip()
        if request.write and ctx.idempotency_key:
            headers["Idempotency-Key"] = ctx.idempotency_key
        return headers, token, call_ref

    def _scrubber(self, token: str) -> Scrubber:
        return ExactValueScrubber(
            (*self.secrets.all_values(), *self._extra_scrub, *self._minted, token)
        )

    def scrubber(self) -> Scrubber:
        """A scrubber over every value this broker holds (for results and events)."""
        return self._scrubber("")


class _Refused(Exception):
    def __init__(self, response: BrokerResponse) -> None:
        super().__init__(response.error)
        self.response = response


def _refuse(code: str, message: str) -> BrokerResponse:
    return BrokerResponse(
        0, {"error": code, "message": message}, sent=False, error=code
    )


def _scrub_json(value: Any, scrubber: Scrubber) -> Any:
    if isinstance(value, str):
        return scrubber.scrub(value)
    if isinstance(value, list):
        return [_scrub_json(v, scrubber) for v in value]
    if isinstance(value, Mapping):
        return {
            scrubber.scrub(str(k)): _scrub_json(v, scrubber) for k, v in value.items()
        }
    return value


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


__all__ = ["BrokerPolicy", "HostBroker", "RateLimiter"]
