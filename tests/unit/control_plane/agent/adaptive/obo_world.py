"""Test world of the OBO layer: a local IdP (in process or on loopback), protected
resources that verify the delegated tokens the way a real system would, and the
broker wired end to end. Nothing here needs a real credential or the internet."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import secrets
from typing import Any, Optional

import httpx
from adaptive_mock_orders import OrdersWorld, Seen
from aiohttp import web

from control_plane.agent.adaptive.domain.events import Actor
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.ports import BrokerRequest, CallContext
from control_plane.agent.adaptive.testing import FakeClock, SequentialIds
from control_plane.agent.adaptive.trust.adapters import (
    PlainHttpUpstream,
    StaticResolver,
    StaticSecrets,
    StoreAudit,
)
from control_plane.agent.adaptive.trust.broker import BrokerPolicy, HostBroker
from control_plane.agent.adaptive.trust.obo.broker import (
    MemoryOboAudit,
    OboBroker,
    OboConnector,
    TenantRegistration,
)
from control_plane.agent.adaptive.trust.obo.custody import LocalKms, TokenCustody
from control_plane.agent.adaptive.trust.obo.dpop import DpopSigner
from control_plane.agent.adaptive.trust.obo.exchanger import OboBrokerExchanger
from control_plane.agent.adaptive.trust.obo.idp import IdpClient
from control_plane.agent.adaptive.trust.obo.jose import SigningKey, sha256_b64u
from control_plane.agent.adaptive.trust.obo.local_idp import (
    LocalIdp,
    ResourceVerifier,
)
from control_plane.agent.adaptive.trust.obo.types import (
    AuthMode,
    GrantLimits,
    OboActor,
    OboPrincipal,
)
from control_plane.agent.adaptive.trust.ports import (
    AuditSink,
    CredentialSpec,
)

TENANT = "tenant-a"
USER = "user-1"
CLIENT_ID = "harness-broker"
SECRET = "client-secret-canary-7c1d9e"  # the broker's client secret
AUDIENCE = "api://orders"
REDIRECT = "https://app.local.test/cb"
READ, WRITE = "orders.read", "orders.write"


def pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(40)
    return verifier, sha256_b64u(verifier)


class IdpShell:
    """Serves ``LocalIdp.handle`` on loopback, so the client speaks real HTTP."""

    def __init__(self, idp: LocalIdp) -> None:
        self.idp = idp
        self.port = 0
        self._runner: Optional[web.AppRunner] = None

    async def start(self) -> IdpShell:
        async def handler(request: web.Request) -> web.Response:
            form = dict(await request.post()) if request.method == "POST" else {}
            reply = self.idp.handle(
                request.method,
                str(request.url),
                {k.lower(): v for k, v in request.headers.items()},
                {k: str(v) for k, v in form.items()},
            )
            return web.json_response(
                reply.body, status=reply.status, headers=reply.headers
            )

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handler)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.idp.issuer = f"http://127.0.0.1:{self.port}"
        return self

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()


@dataclasses.dataclass
class IdpEnv:
    """A local IdP, a registered client and an adapter talking to it."""

    clock: FakeClock
    idp: LocalIdp
    adapter: IdpClient
    client_key: Optional[SigningKey]
    shell: Optional[IdpShell]
    http: httpx.AsyncClient
    resources: dict[str, str]

    def now_s(self) -> float:
        return self.clock.now_ms() / 1000.0

    def code(
        self, user: str = USER, scopes: Optional[set[str]] = None
    ) -> tuple[str, str]:
        verifier, challenge = pkce()
        code = self.idp.consent(
            tenant=TENANT,
            user=user,
            client_id=CLIENT_ID,
            scopes=scopes or {READ, WRITE},
            redirect_uri=REDIRECT,
            code_challenge=challenge,
        )
        return code, verifier

    async def consented(self, user: str = USER, scopes: Optional[set[str]] = None):
        code, verifier = self.code(user, scopes)
        return await self.adapter.exchange_code(
            code=code, redirect_uri=REDIRECT, code_verifier=verifier
        )

    async def stop(self) -> None:
        await self.http.aclose()
        if self.shell:
            await self.shell.stop()


async def build_idp_env(
    *,
    auth: str = "secret",  # secret | jwt
    dpop: bool = False,
    nonce: bool = False,
    loopback: bool = False,
    resources: Optional[dict[str, str]] = None,
    clock: Optional[FakeClock] = None,
    actor_key: Optional[SigningKey] = None,
) -> IdpEnv:
    clock = clock or FakeClock()
    now = lambda: clock.now_ms() / 1000.0  # noqa: E731
    idp = LocalIdp(now_s=now, require_dpop_nonce=nonce)
    shell = None
    if loopback:
        shell = await IdpShell(idp).start()
        http = httpx.AsyncClient(trust_env=False)
    else:
        http = httpx.AsyncClient(transport=idp.transport(), trust_env=False)
    resources = resources or {"https://orders.example.com": AUDIENCE}
    client_key = SigningKey() if auth == "jwt" else None
    registered_actor = SigningKey()
    idp.register_client(
        tenant=TENANT,
        client_id=CLIENT_ID,
        scopes={READ, WRITE},
        resources=resources,
        secret=SECRET if auth == "secret" else "",
        jwk=client_key.jwk if client_key else None,
        actor_jwk=registered_actor.jwk,
        redirect_uris={REDIRECT},
    )
    adapter = IdpClient(
        token_endpoint=f"{idp.issuer}/token",
        client_id=CLIENT_ID,
        client_secret=SECRET if auth == "secret" else "",
        client_key=client_key,
        actor_key=actor_key or registered_actor,
        revocation_endpoint=f"{idp.issuer}/revoke",
        dpop=DpopSigner() if dpop else None,
        now_s=now,
        http=http,
    )
    return IdpEnv(clock, idp, adapter, client_key, shell, http, resources)


# ---------- protected resources ----------


class OboOrdersWorld(OrdersWorld):
    """The orders mock, but it accepts only delegated tokens (verified like a
    real resource server) instead of a static one."""

    def __init__(self, idp: LocalIdp, now_s: Any, *, require_nonce: bool = False):
        super().__init__("unused-static-token")
        self.verifier = ResourceVerifier(
            idp, audience=AUDIENCE, now_s=now_s, require_nonce=require_nonce
        )
        self.claims: list[Optional[dict[str, Any]]] = []
        self.raw: list[dict[str, str]] = []

    def _see(self, request: web.Request) -> bool:  # type: ignore[override]
        headers = {k.lower(): v for k, v in request.headers.items()}
        url = f"http://{request.host}{request.path}"
        claims, _ = self.verifier.verify(headers, request.method, url)
        self.claims.append(claims)
        self.raw.append(headers)
        ok = claims is not None
        self.requests.append(
            Seen(
                request.method,
                request.path,
                dict(request.query),
                ok,
                request.headers.get("Idempotency-Key"),
                request.headers.get("Authorization"),
                request.headers.get("User-Agent"),
            )
        )
        return ok


class ProbeResource:
    """A tiny protected resource for call-level tests: answers 200 with who the
    token says is calling, or 401 with the right challenge headers."""

    def __init__(self, idp: LocalIdp, now_s: Any, *, require_nonce: bool = False):
        self.verifier = ResourceVerifier(
            idp, audience=AUDIENCE, now_s=now_s, require_nonce=require_nonce
        )
        self.seen: list[dict[str, Any]] = []
        self.port = 0
        self.force_401 = False
        self._runner: Optional[web.AppRunner] = None

    @property
    def host(self) -> str:
        return f"crm.mock.test:{self.port}"

    async def start(self) -> ProbeResource:
        async def handler(request: web.Request) -> web.Response:
            headers = {k.lower(): v for k, v in request.headers.items()}
            url = f"http://{request.host}{request.path}"
            claims, (status, error, challenge) = self.verifier.verify(
                headers, request.method, url
            )
            if self.force_401 and claims is not None:
                claims, status, error, challenge = None, 401, "x", "Bearer"
            body = await request.text()
            self.seen.append(
                {
                    "method": request.method,
                    "path": request.path,
                    "status": 200 if claims else status,
                    "claims": claims,
                    "body": body,
                    "headers": headers,
                }
            )
            if claims is None:
                extra = {"WWW-Authenticate": challenge}
                if self.verifier.require_nonce:
                    extra["DPoP-Nonce"] = self.verifier.nonce
                return web.json_response({"error": error}, status=401, headers=extra)
            return web.json_response(
                {
                    "ok": True,
                    "sub": claims["sub"],
                    "act": claims.get("act"),
                    "scope": claims["scope"],
                }
            )

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handler)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        return self

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()


class Audit(AuditSink):
    def __init__(self) -> None:
        self.intents: list[Any] = []
        self.records: list[Any] = []

    async def intend(self, scope, actor, body) -> None:
        self.intents.append(body)

    async def record(self, scope, actor, body) -> None:
        self.records.append(body)


# ---------- the broker, end to end ----------


@dataclasses.dataclass
class OboHarness:
    env: IdpEnv
    resource: Any
    broker: OboBroker
    exchanger: OboBrokerExchanger
    host_broker: HostBroker
    obo_audit: MemoryOboAudit
    audit: Audit
    secrets: StaticSecrets
    connector: str
    kms: LocalKms
    credential: str = "crm"

    @property
    def clock(self) -> FakeClock:
        return self.env.clock

    @property
    def principal(self) -> OboPrincipal:
        return OboPrincipal(TENANT, USER)

    def limits(self, **over: Any) -> GrantLimits:
        base = dict(
            scopes=frozenset({READ, WRITE}),
            hosts=frozenset({self.connector}),
            methods=frozenset({"GET", "POST"}),
            budget=50,
            expires_at_ms=self.clock.now_ms() + 3_600_000,
            max_depth=2,
        )
        base.update(over)
        return GrantLimits(**base)

    def child_limits(self, root: Any, **over: Any) -> GrantLimits:
        base = dict(
            scopes=frozenset({READ}),
            hosts=root.limits.hosts,
            methods=frozenset({"GET"}),
            budget=5,
            expires_at_ms=root.limits.expires_at_ms,
            max_depth=0,
        )
        base.update(over)
        return GrantLimits(**base)

    async def consent(self, user: str = USER, limits: Optional[GrantLimits] = None):
        code, verifier = self.env.code(user)
        return await self.broker.complete_consent(
            principal=OboPrincipal(TENANT, user),
            actor=OboActor("adaptive", "run-1"),
            connector=self.connector,
            limits=limits or self.limits(),
            code=code,
            redirect_uri=REDIRECT,
            code_verifier=verifier,
        )

    def ctx(self, user: str = USER, actor: Optional[Actor] = None) -> CallContext:
        return CallContext(
            scope=Scope(TENANT, user),
            run_id="run-1",
            principal=user,
            actor=actor or Actor("adaptive", "run-1"),
            call_id="c1",
            tool="t",
            version_hash="h",
        )

    async def call(
        self,
        method: str = "GET",
        path: str = "/records/1",
        body: Any = None,
        user: str = USER,
        actor: Optional[Actor] = None,
    ):
        request = BrokerRequest(
            connector=self.connector,
            method=method,
            path=path,
            query={},
            headers={},
            body=body,
            credential=self.credential,
            write=method not in ("GET", "HEAD"),
        )
        return await self.host_broker.call(request, self.ctx(user, actor))

    async def stop(self) -> None:
        await self.resource.stop()
        await self.env.stop()


async def build_harness(
    *,
    dpop: bool = True,
    auth: str = "jwt",
    resource_nonce: bool = False,
    idp_nonce: bool = False,
    clock: Optional[FakeClock] = None,
    resource_cls: str = "probe",
    credential: str = "crm",
    store: Any = None,
) -> OboHarness:
    clock = clock or FakeClock()
    now = lambda: clock.now_ms() / 1000.0  # noqa: E731
    env = await build_idp_env(
        auth=auth, dpop=dpop, nonce=idp_nonce, clock=clock, resources={}
    )
    if resource_cls == "orders":
        resource: Any = await OboOrdersWorld(
            env.idp, now, require_nonce=resource_nonce
        ).start()
    else:
        resource = await ProbeResource(
            env.idp, now, require_nonce=resource_nonce
        ).start()
    host = resource.host
    origin = f"http://{host}"
    env.idp.clients[CLIENT_ID].resources[origin] = AUDIENCE
    ids = SequentialIds()
    kms = LocalKms()
    audit = MemoryOboAudit()
    connector = OboConnector(
        mode=AuthMode.OBO_EXCHANGE,
        idp=env.adapter,
        audience={origin: AUDIENCE},
        read_scopes=(READ,),
        write_scopes=(WRITE,),
    )
    broker = OboBroker(
        clock=clock,
        ids=ids,
        custody=TokenCustody(kms, clock.now_ms),
        connectors={host: connector},
        audit=audit,
    )
    broker.admin_register(
        TenantRegistration(
            tenant=TENANT,
            connector=host,
            scopes=frozenset({READ, WRITE}),
            hosts=frozenset({host}),
            methods=frozenset({"GET", "POST"}),
            max_budget=100,
            max_ttl_ms=86_400_000,
            max_depth=2,
        )
    )
    exchanger = OboBrokerExchanger(broker)
    secrets_ = StaticSecrets().add(
        CredentialSpec(credential, hosts=(host,), obo=True, audience=host), ""
    )
    audit_sink = StoreAudit(store, ids) if store is not None else Audit()
    host_broker = HostBroker(
        secrets=secrets_,
        upstream=PlainHttpUpstream(),
        resolver=StaticResolver(
            {"crm.mock.test": ("127.0.0.1",), "orders.mock.test": ("127.0.0.1",)}
        ),
        audit=audit_sink,
        clock=clock,
        policy=BrokerPolicy(
            allowed_hosts=frozenset({host}),
            allow_private=True,
            rate_per_minute=6000,
            burst=500,
        ),
        obo=exchanger,
        extra_scrub=(SECRET,),
    )
    return OboHarness(
        env,
        resource,
        broker,
        exchanger,
        host_broker,
        audit,
        audit_sink,
        secrets_,
        host,
        kms,
        credential,
    )


def b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def dumps(value: Any) -> str:
    return json.dumps(value, default=str)
