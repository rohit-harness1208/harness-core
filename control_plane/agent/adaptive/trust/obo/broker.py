"""The OBO broker: grants, custody, token exchange, capability tokens, audit.

It decides WHICH identity an upstream call carries. Two token layers:

- the agent or sandbox holds at most a capability token (1 to 5 minutes,
  sender-constrained, ``sub`` = rep, ``act`` = agent/run, payload hash, depth);
- upstream tokens (resource-bound, audience-bound, scope-attenuated, DPoP-bound
  when the IdP says so) live ONLY in this object's memory, minted per call or
  briefly cached, and are scrubbed from anything that leaves.

``authorize`` order (ported from harness-next ``obo.ts``; any refusal is an
``OboError`` with a stable code and NOTHING is sent): capability signature,
expiry, revocation, proof of possession (DPoP, bound to key, request and
token), proof replay, grant lookup, principal and connector match, grant
usability (state, expiry, every ancestor), payload binding, host, method,
scope, audit intent (fail closed), budget, upstream credential.

On ``invalid_grant`` (or a revocation signal) the broker drops cached tokens,
cascades to child grants, pauses dependent routines, alerts the rep, and never
retries or falls back to another identity.
"""

from __future__ import annotations

import asyncio
import dataclasses
import secrets
import uuid
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlsplit

from control_plane.agent.adaptive.ports import Clock, IdGen
from control_plane.agent.adaptive.trust.obo.capability import (
    MAX_TTL_S,
    MIN_TTL_S,
    RAR_TYPE,
    CapabilityClaims,
    CapabilityHolder,
    payload_hash,
    sign_capability,
    verify_capability,
)
from control_plane.agent.adaptive.trust.obo.custody import (
    CustodyRecord,
    RefreshLease,
    TokenCustody,
)
from control_plane.agent.adaptive.trust.obo.dpop import (
    ReplayCache,
    origin_of,
    verify_proof,
)
from control_plane.agent.adaptive.trust.obo.grants import GrantStore, host_allowed
from control_plane.agent.adaptive.trust.obo.idp import (
    IdentityProvider,
    IdpError,
    IdpToken,
)
from control_plane.agent.adaptive.trust.obo.streams import (
    REG,
    Owner,
    StreamRace,
    StreamStore,
)
from control_plane.agent.adaptive.trust.obo.types import (
    AuthMode,
    Grant,
    GrantChange,
    GrantLimits,
    GrantState,
    OboActor,
    OboAuditRecord,
    OboCall,
    OboError,
    OboPrincipal,
)

READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_SKEW_MS = 5_000


# ---------- ports ----------


class OboAuditSink(ABC):
    """Append-only. If ``append`` raises, the call is refused (fail closed)."""

    @abstractmethod
    async def append(self, record: OboAuditRecord) -> None: ...


class MemoryOboAudit(OboAuditSink):
    def __init__(self) -> None:
        self.records: list[OboAuditRecord] = []
        self.fail = False

    async def append(self, record: OboAuditRecord) -> None:
        if self.fail:
            raise OSError("audit log down")
        self.records.append(record)


class RoutineRegistry:
    """Unattended routines that run under a grant. A grant leaving ``active``
    pauses its routines (and its descendants', whose changes arrive too); they
    resume only through an explicit ``resume`` after the rep re-consents."""

    def __init__(self) -> None:
        self._by_grant: dict[str, set[str]] = {}
        self.paused: dict[str, str] = {}

    def bind(self, grant_id: str, routine_id: str) -> None:
        self._by_grant.setdefault(grant_id, set()).add(routine_id)

    def pause_for(self, grant_id: str, reason: str) -> list[str]:
        hit = sorted(self._by_grant.get(grant_id, ()))
        for routine in hit:
            self.paused[routine] = reason
        return hit

    def resume(self, routine_id: str) -> None:
        self.paused.pop(routine_id, None)

    def is_paused(self, routine_id: str) -> bool:
        return routine_id in self.paused


@dataclasses.dataclass(frozen=True)
class OboConnector:
    """Per-connector OBO configuration (set by the tenant admin, in config)."""

    mode: AuthMode
    idp: IdentityProvider
    #: origin -> the IdP's audience identifier (Entra and Keycloak want an app
    #: or client id, not a URL); ``resource`` (RFC 8707) is always sent too
    audience: dict[str, str] = dataclasses.field(default_factory=dict)
    #: scopes a call needs, by kind of method; checked against the grant and
    #: requested from the IdP (attenuation). None: no scope is requested.
    read_scopes: tuple[str, ...] = ()
    write_scopes: tuple[str, ...] = ()
    #: writes get a token whose RAR authorization details carry the payload
    #: hash, minted per call and never cached
    bind_writes: bool = True


@dataclasses.dataclass(frozen=True)
class TenantRegistration:
    """What the tenant admin allowed for an app. A rep's consent can only
    narrow this, never widen it."""

    tenant: str
    connector: str
    scopes: frozenset[str]
    hosts: frozenset[str]
    methods: frozenset[str]
    max_budget: int
    max_ttl_ms: int
    max_depth: int = 1


@dataclasses.dataclass(frozen=True)
class Authorization:
    call_id: str
    grant_id: str
    capability_jti: str
    token_type: str
    #: broker-internal: never returned to the agent
    token: str = dataclasses.field(repr=False, default="")
    headers: dict[str, str] = dataclasses.field(repr=False, default_factory=dict)
    payload_hash: str = ""
    mode: str = ""


@dataclasses.dataclass
class _Cached:
    token: str
    token_type: str
    expires_ms: int


class OboBroker:
    def __init__(
        self,
        *,
        clock: Clock,
        ids: IdGen,
        custody: TokenCustody,
        connectors: dict[str, OboConnector],
        audit: OboAuditSink,
        routines: Optional[RoutineRegistry] = None,
        capability_key: Optional[bytes] = None,
        on_change: Optional[Callable[[GrantChange], None]] = None,
        streams: Optional[StreamStore] = None,
        refresh_poll_s: float = 0.05,
    ) -> None:
        self.clock = clock
        self.ids = ids
        self.custody = custody
        self.connectors = connectors
        self.audit = audit
        self.routines = routines or RoutineRegistry()
        self._key = capability_key or secrets.token_bytes(32)
        self._on_change = on_change
        self.streams = streams
        self.grants = GrantStore(clock, ids, self._changed, streams)
        #: names this process in refresh leases (who holds a rotation)
        self.worker_id = uuid.uuid4().hex[:8]
        self.refresh_poll_s = refresh_poll_s
        self._reg_seq: dict[tuple[str, str], int] = {}
        #: the broker's own holder key, for calls it makes for the agent
        self.holder = CapabilityHolder()
        self.changes: list[GrantChange] = []
        self.registrations: dict[tuple[str, str], TenantRegistration] = {}
        self._cache: dict[str, _Cached] = {}
        self._replay = ReplayCache()
        self._revoked_jti: set[str] = set()
        self._pending: dict[str, OboAuditRecord] = {}
        self._inflight: dict[str, asyncio.Future[Any]] = {}
        #: every upstream token ever minted: the scrubber and leak scan read it
        self.minted: list[str] = []

    # ---------- time ----------

    def _now_ms(self) -> int:
        return self.clock.now_ms()

    def _now_s(self) -> float:
        return self._now_ms() / 1000.0

    # ---------- registration and consent ----------

    def admin_register(self, registration: TenantRegistration) -> None:
        """The tenant admin registers the app and its ceilings. Per-rep
        consent alone may violate tenant policy, so it needs this first."""
        if registration.connector not in self.connectors:
            raise OboError("unknown_connector", registration.connector)
        key = (registration.tenant, registration.connector)
        if self.streams is not None:
            name = f"{key[0]}|{key[1]}"
            for _ in range(8):
                try:
                    self.streams.append(
                        REG,
                        name,
                        "registered",
                        _reg_to_dict(registration),
                        expect_seq=self.streams.head_seq(REG, name),
                        owner=Owner(key[0], "", key[1], "registered"),
                    )
                    break
                except StreamRace:
                    continue
            else:
                raise OboError("busy", "registration is changing; retry")
            self._reg_seq[key] = self.streams.head_seq(REG, name)
        self.registrations[key] = registration

    def registration(self, tenant: str, connector: str) -> Optional[TenantRegistration]:
        """The tenant's registration as stored now (another process may have
        registered or changed it)."""
        key = (tenant, connector)
        if self.streams is not None:
            name = f"{tenant}|{connector}"
            head = self.streams.head_seq(REG, name)
            if head != self._reg_seq.get(key, 0):
                entries = self.streams.read(REG, name)
                if entries:
                    self.registrations[key] = _reg_from_dict(entries[-1].body)
                self._reg_seq[key] = head
        return self.registrations.get(key)

    def list_registrations(self, tenant: str) -> list[TenantRegistration]:
        if self.streams is not None:
            for name in self.streams.find(REG, tenant=tenant):
                _, _, connector = name.partition("|")
                self.registration(tenant, connector)
        return sorted(
            (r for (t, _), r in self.registrations.items() if t == tenant),
            key=lambda r: r.connector,
        )

    def _check_registration(
        self, principal: OboPrincipal, connector: str, limits: GrantLimits
    ) -> None:
        reg = self.registration(principal.tenant, connector)
        if reg is None:
            raise OboError(
                "not_registered", "the tenant admin has not registered this app"
            )
        now = self._now_ms()
        if not limits.scopes <= reg.scopes:
            raise OboError(
                "exceeds_registration", "scopes wider than the admin allowed"
            )
        if not all(host_allowed(h, reg.hosts) for h in limits.hosts):
            raise OboError("exceeds_registration", "hosts wider than the admin allowed")
        if not limits.methods <= reg.methods:
            raise OboError("exceeds_registration", "methods wider than allowed")
        if limits.budget > reg.max_budget or limits.max_depth > reg.max_depth:
            raise OboError("exceeds_registration", "budget or depth wider than allowed")
        if limits.expires_at_ms - now > reg.max_ttl_ms:
            raise OboError("exceeds_registration", "lifetime longer than allowed")

    def register_root(
        self,
        *,
        principal: OboPrincipal,
        actor: OboActor,
        connector: str,
        limits: GrantLimits,
        credential: CustodyRecord,
    ) -> Grant:
        """A root grant after the rep consented. The credential goes straight
        to custody; the agent never sees it."""
        conn = self.connectors.get(connector)
        if conn is None:
            raise OboError("unknown_connector", connector)
        self._check_registration(principal, connector, limits)
        grant = self.grants.mint_root(
            principal=principal,
            actor=actor,
            connector=connector,
            mode=conn.mode,
            limits=limits,
        )
        self.custody.put(grant.id, principal, credential)
        return grant

    async def complete_consent(
        self,
        *,
        principal: OboPrincipal,
        actor: OboActor,
        connector: str,
        limits: GrantLimits,
        code: str,
        redirect_uri: str,
        code_verifier: str,
    ) -> Grant:
        """The rep's consent callback (authorization code with PKCE)."""
        conn = self.connectors.get(connector)
        if conn is None:
            raise OboError("unknown_connector", connector)
        self._check_registration(principal, connector, limits)
        try:
            token = await conn.idp.exchange_code(
                code=code, redirect_uri=redirect_uri, code_verifier=code_verifier
            )
        except IdpError as error:
            raise OboError(error.kind, error.error) from None
        if conn.mode is AuthMode.USER_OAUTH and not token.refresh_token:
            raise OboError("no_refresh_token", "offline access was not granted")
        record = CustodyRecord(
            refresh_token=token.refresh_token,
            subject_token=token.access_token
            if conn.mode is AuthMode.OBO_EXCHANGE
            else "",
            subject_expires_ms=self._now_ms() + token.expires_in * 1000,
        )
        return self.register_root(
            principal=principal,
            actor=actor,
            connector=connector,
            limits=limits,
            credential=record,
        )

    def mint_child(self, parent_id: str, *, worker: str, limits: GrantLimits) -> Grant:
        return self.grants.mint_child(parent_id, worker=worker, limits=limits)

    # ---------- persistence ----------

    def snapshot(self) -> dict[str, Any]:
        """Grants and custody CIPHERTEXT (refresh tokens wrapped by the KMS):
        safe to persist; restoring needs the same KMS key."""
        return {
            "v": 1,
            "grants": [g.to_dict() for g in self.grants.all()],
            "custody": self.custody.export_ciphertext(),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        if snap.get("v") != 1:
            raise OboError("bad_snapshot", "unknown snapshot version")
        self.grants.restore([Grant.from_dict(g) for g in snap["grants"]])
        self.custody.import_ciphertext(snap["custody"])

    # ---------- lifecycle ----------

    def _changed(self, change: GrantChange) -> None:
        self._drop_cache(change.grant_id)
        if change.after is GrantState.REVOKED:
            self.custody.delete(change.grant_id, change.principal)
        if change.after is not GrantState.ACTIVE:
            self.routines.pause_for(change.grant_id, change.after.value)
        self.changes.append(change)
        if self._on_change:
            self._on_change(change)

    def set_state(
        self, grant_id: str, to: GrantState, reason: str
    ) -> list[GrantChange]:
        return self.grants.set_state(grant_id, to, reason)

    def on_revocation_signal(
        self, grant_id: str, reason: str = "revocation signal"
    ) -> list[GrantChange]:
        """An IdP webhook or the rep disconnecting the app."""
        return self.grants.set_state(grant_id, GrantState.REVOKED, reason)

    async def revoke(
        self, grant_id: str, reason: str = "revoked by rep"
    ) -> tuple[bool, list[GrantChange]]:
        """Revoke AND kill the refresh token at the IdP (RFC 7009, root grants),
        then locally. Local revocation alone leaves a live refresh token."""
        grant = self.grants.get(grant_id)
        idp_revoked = False
        if grant is not None and grant.parent_id is None:
            record = self.custody.get(grant.id, grant.principal)
            conn = self.connectors.get(grant.connector)
            if record and record.refresh_token and conn:
                idp_revoked = await conn.idp.revoke(record.refresh_token)
        return idp_revoked, self.grants.set_state(grant_id, GrantState.REVOKED, reason)

    def reconsent(self, grant_id: str, credential: CustodyRecord) -> list[GrantChange]:
        """The rep consented again: the root returns to active; children and
        routines stay as they are until re-minted or resumed explicitly."""
        grant = self.grants.get(grant_id)
        if grant is None or grant.state is GrantState.REVOKED:
            return []
        self.custody.put(grant_id, grant.principal, credential)
        return self.grants.set_state(grant_id, GrantState.ACTIVE, "re-consented")

    def supports_routines(self, grant_id: str) -> bool:
        """Unattended routines need a refresh token in custody."""
        grant = self.grants.get(grant_id)
        if grant is None:
            return False
        record = self.custody.get(self.grants.root_of(grant).id, grant.principal)
        return bool(record and record.refresh_token)

    # ---------- capability tokens ----------

    def mint_capability(
        self,
        grant_id: str,
        holder_jkt: str,
        *,
        ttl_s: int = 120,
        bind_call: Optional[OboCall] = None,
    ) -> str:
        grant = self.grants.get(grant_id)
        if grant is None:
            raise OboError("grant_unknown", "unknown grant")
        why = self.grants.usability(grant)
        if why:
            raise OboError(_state_code(grant, why), f"grant not usable: {why}")
        ttl = min(MAX_TTL_S, max(MIN_TTL_S, ttl_s))
        iat = int(self._now_s())
        exp = min(iat + ttl, grant.limits.expires_at_ms // 1000)
        ph = payload_hash(bind_call) if bind_call else ""
        detail: dict[str, Any] = {
            "type": RAR_TYPE,
            "locations": sorted(grant.limits.hosts),
            "actions": sorted(grant.limits.methods),
            "scopes": sorted(grant.limits.scopes),
        }
        if ph:
            detail["payload_hash"] = ph
        claims = CapabilityClaims(
            sub=grant.principal.user,
            tenant=grant.principal.tenant,
            act={
                "agent": grant.actor.agent,
                "run_id": grant.actor.run_id,
                "chain": list(grant.actor.chain),
            },
            grant=grant.id,
            aud=grant.connector,
            authorization_details=(detail,),
            jkt=holder_jkt,
            depth=grant.depth,
            iat=iat,
            exp=exp,
            jti=uuid.uuid4().hex,
            ph=ph,
        )
        return sign_capability(self._key, claims)

    def revoke_capability(self, jti: str) -> None:
        self._revoked_jti.add(jti)

    # ---------- the call path ----------

    async def authorize_for(
        self,
        principal: OboPrincipal,
        connector: str,
        call: OboCall,
        worker: str = "",
    ) -> Authorization:
        """The broker's own path for a call it makes for the agent: find the
        rep's NEWEST root grant (never an older identity), mint a capability
        bound to this exact call, prove possession with the broker's own key,
        then ``authorize``. Fully inside this process. A delegated ``worker``
        acts only under ITS child grant, never the root's wider authority."""
        grant = self.grants.root_for(principal, connector)
        if grant is None:
            raise OboError(
                "grant_unknown", f"the rep has not connected {connector}; connect it"
            )
        if worker:
            mine = [
                g
                for g in self.grants.descendants(grant.id)
                if g.actor.chain and g.actor.chain[-1] == worker
            ]
            if not mine:
                raise OboError(
                    "grant_unknown", f"worker {worker!r} holds no delegated grant"
                )
            grant = max(mine, key=lambda g: g.created_ms)
        conn = self.connectors[connector]
        method = call.method.upper()
        kind = conn.read_scopes if method in READ_METHODS else conn.write_scopes
        call = dataclasses.replace(call, method=method, scopes=call.scopes or kind)
        token = self.mint_capability(grant.id, self.holder.jkt, bind_call=call)
        proof = self.holder.proof(token, method, call.url, self._now_s())
        return await self.authorize(token, proof, call, principal)

    async def authorize(
        self,
        capability: str,
        proof: str,
        call: OboCall,
        principal: Optional[OboPrincipal] = None,
    ) -> Authorization:
        call_id = f"call_{uuid.uuid4().hex[:12]}"
        now_s = self._now_s()
        claims = verify_capability(self._key, capability)
        if claims is None:
            raise await self._deny(call_id, "invalid_capability", "capability invalid")
        if now_s >= claims.exp:
            raise await self._deny(
                call_id, "expired_capability", "capability expired", claims
            )
        if claims.jti in self._revoked_jti:
            raise await self._deny(
                call_id, "invalid_capability", "capability revoked", claims
            )
        method = call.method.upper()
        check = verify_proof(
            proof,
            method=method,
            url=call.url,
            now_s=now_s,
            access_token=capability,
            expected_jkt=claims.jkt,
        )
        if not check.ok:
            raise await self._deny(call_id, "bad_proof", f"proof: {check.why}", claims)
        if not self._replay.check_and_add(check.jti, now_s):
            raise await self._deny(call_id, "replayed_proof", "proof replayed", claims)
        grant = self.grants.get(claims.grant)
        if grant is None:
            raise await self._deny(call_id, "grant_unknown", "no such grant", claims)
        if principal is not None and principal != grant.principal:
            raise await self._deny(
                call_id, "principal_mismatch", "host principal differs", claims, grant
            )
        if (claims.sub, claims.tenant) != (
            grant.principal.user,
            grant.principal.tenant,
        ):
            raise await self._deny(
                call_id, "principal_mismatch", "token principal differs", claims, grant
            )
        if claims.aud != grant.connector:
            raise await self._deny(
                call_id, "connector_mismatch", "audience differs", claims, grant
            )
        parts = urlsplit(call.url)
        why = self.grants.usability(grant)
        ph = payload_hash(dataclasses.replace(call, method=method))
        if why:
            raise await self._deny(
                call_id, _state_code(grant, why), why, claims, grant, ph, parts
            )
        if claims.ph and claims.ph != ph:
            raise await self._deny(
                call_id,
                "payload_mismatch",
                "call differs from the one the token was bound to",
                claims,
                grant,
                ph,
                parts,
            )
        netloc = parts.netloc.lower()
        if not host_allowed(netloc, grant.limits.hosts):
            raise await self._deny(
                call_id,
                "host_not_allowed",
                f"host {netloc} outside grant",
                claims,
                grant,
                ph,
                parts,
            )
        if method not in grant.limits.methods:
            raise await self._deny(
                call_id,
                "method_not_allowed",
                f"method {method} outside grant",
                claims,
                grant,
                ph,
                parts,
            )
        need = tuple(call.scopes)
        if not set(need) <= grant.limits.scopes:
            raise await self._deny(
                call_id,
                "scope_not_allowed",
                "scope outside grant",
                claims,
                grant,
                ph,
                parts,
            )
        base = self._record(call_id, "intent", grant, claims.jti, ph, parts, method)
        try:  # intent first; if it cannot be kept, nothing is minted or sent
            await self.audit.append(dataclasses.replace(base, outcome="allowed"))
        except Exception:
            raise OboError(
                "audit_unavailable", "audit write failed; call refused"
            ) from None
        if not self.grants.charge(grant):
            raise await self._deny(
                call_id,
                "budget_exhausted",
                "budget exhausted",
                claims,
                grant,
                ph,
                parts,
            )
        try:
            token, token_type, headers = await self._upstream(
                grant, call, need, method, ph
            )
        except OboError as error:
            await self._safe_append(
                dataclasses.replace(
                    base,
                    phase="result",
                    outcome="denied",
                    code=error.code,
                    detail=error.message,
                )
            )
            raise
        self._pending[call_id] = base
        return Authorization(
            call_id=call_id,
            grant_id=grant.id,
            capability_jti=claims.jti,
            token_type=token_type,
            token=token,
            headers=headers,
            payload_hash=ph,
            mode=grant.mode.value,
        )

    async def record_result(
        self, auth: Authorization, outcome: str, detail: str = ""
    ) -> None:
        base = self._pending.pop(auth.call_id, None)
        if base is not None:
            await self._safe_append(
                dataclasses.replace(
                    base,
                    phase="result",
                    ts_ms=self._now_ms(),
                    outcome=outcome,
                    detail=detail,
                )
            )

    def remember_resource_nonce(
        self, connector: str, url: str, nonce: Optional[str]
    ) -> None:
        conn = self.connectors.get(connector)
        if conn is not None and conn.idp.dpop is not None:
            conn.idp.dpop.remember_nonce(url, nonce)

    def report_upstream_auth_failure(
        self, grant_id: str, reason: str = "upstream rejected the credential"
    ) -> list[GrantChange]:
        """An upstream answered 401 for a token we injected, twice: the same
        as invalid_grant."""
        return self.grants.set_state(grant_id, GrantState.NEEDS_RECONSENT, reason)

    def invalidate_upstream(self, grant_id: str) -> bool:
        """Drop cached tokens when the grant can mint another one (a refresh
        token in custody); the caller retries ONCE."""
        grant = self.grants.get(grant_id)
        if grant is None:
            return False
        root = self.grants.root_of(grant)
        record = self.custody.get(root.id, root.principal)
        if not record or not record.refresh_token:
            return False
        self._drop_cache(root.id)
        return True

    # ---------- upstream credentials (broker memory only) ----------

    async def _upstream(
        self,
        grant: Grant,
        call: OboCall,
        scopes: tuple[str, ...],
        method: str,
        ph: str,
    ) -> tuple[str, str, dict[str, str]]:
        conn = self.connectors[grant.connector]
        root = self.grants.root_of(grant)
        origin = origin_of(call.url)
        bound = conn.bind_writes and method not in READ_METHODS
        key = f"{grant.id}|{origin}|{' '.join(sorted(scopes))}"
        hit = None if bound else self._cache.get(key)
        if hit is not None and hit.expires_ms - _SKEW_MS > self._now_ms():
            return (
                hit.token,
                hit.token_type,
                self._headers(conn, hit.token, hit.token_type, method, call.url),
            )
        details = [
            {
                "type": RAR_TYPE,
                "locations": [origin],
                "actions": [method],
                "scopes": list(scopes),
                **({"payload_hash": ph} if bound else {}),
            }
        ]
        try:
            token = await self._acquire(conn, grant, root, origin, scopes, details)
        except IdpError as error:
            if error.grant_dead:
                state = (
                    GrantState.REVOKED
                    if error.kind == "revoked"
                    else GrantState.NEEDS_RECONSENT
                )
                self._drop_cache(root.id)
                self.grants.set_state(root.id, state, f"{error.error}")
                raise OboError(error.kind, "the rep must re-authorise access") from None
            raise OboError(
                "upstream_error" if error.kind == "unavailable" else error.kind,
                f"IdP error {error.error}",
            ) from None
        self.minted.append(token.access_token)
        if not bound:
            self._cache[key] = _Cached(
                token.access_token,
                token.token_type,
                self._now_ms() + token.expires_in * 1000,
            )
        return (
            token.access_token,
            token.token_type,
            self._headers(conn, token.access_token, token.token_type, method, call.url),
        )

    async def _acquire(
        self,
        conn: OboConnector,
        grant: Grant,
        root: Grant,
        origin: str,
        scopes: tuple[str, ...],
        details: list[dict[str, Any]],
    ) -> Any:
        audience = conn.audience.get(origin, "")
        bound_jkt = conn.idp.dpop.jkt if conn.idp.dpop is not None else ""
        if conn.mode is AuthMode.USER_OAUTH:
            access_key = f"{origin}|{' '.join(sorted(scopes))}"

            def cached(record: CustodyRecord) -> Optional[IdpToken]:
                if (
                    record.access_token
                    and record.access_key == access_key
                    and record.bound_jkt == bound_jkt
                    and record.access_expires_ms - _SKEW_MS > self._now_ms()
                ):
                    return IdpToken(
                        access_token=record.access_token,
                        token_type=record.access_type or "Bearer",
                        expires_in=max(
                            1, (record.access_expires_ms - self._now_ms()) // 1000
                        ),
                    )
                return None

            async def refresh(
                record: CustodyRecord,
            ) -> tuple[IdpToken, dict[str, Any]]:
                token = await conn.idp.refresh(
                    refresh_token=record.refresh_token,
                    resource=origin,
                    scopes=scopes,
                )
                return token, {
                    "refresh_token": token.refresh_token or record.refresh_token,
                    "access_token": token.access_token,
                    "access_type": token.token_type,
                    "access_key": access_key,
                    "access_expires_ms": self._now_ms() + token.expires_in * 1000,
                    "bound_jkt": bound_jkt,
                }

            return await self._rotating(root, cached, refresh)
        if conn.mode is AuthMode.USER_TOKEN:
            held = self._need_record(root)
            if not held.user_token:
                raise IdpError(
                    "invalid_grant", "no user token in custody", 400, "needs_reconsent"
                )
            return IdpToken(access_token=held.user_token, expires_in=60)
        record = self._need_record(root)

        def subject_fresh(rec: CustodyRecord) -> bool:
            return bool(
                rec.subject_token
                and rec.bound_jkt == bound_jkt
                and rec.subject_expires_ms - _SKEW_MS > self._now_ms()
            )

        if not subject_fresh(record):
            if not record.refresh_token:
                raise IdpError(
                    "invalid_grant",
                    "subject token expired, no refresh token",
                    400,
                    "needs_reconsent",
                )

            async def renew(rec: CustodyRecord) -> tuple[IdpToken, dict[str, Any]]:
                token = await conn.idp.refresh(refresh_token=rec.refresh_token)
                return token, {
                    "refresh_token": token.refresh_token or rec.refresh_token,
                    "subject_token": token.access_token,
                    "subject_expires_ms": self._now_ms() + token.expires_in * 1000,
                    "bound_jkt": bound_jkt,
                }

            await self._rotating(
                root, lambda rec: IdpToken("x") if subject_fresh(rec) else None, renew
            )
            record = self._need_record(root)
        return await conn.idp.exchange(
            subject_token=record.subject_token,
            actor=grant.actor,
            resource=origin,
            audience=audience,
            scopes=scopes,
            authorization_details=details,
        )

    def _need_record(self, root: Grant) -> CustodyRecord:
        record = self.custody.get(root.id, root.principal)
        if record is None:
            raise IdpError(
                "invalid_grant", "no credential in custody", 400, "needs_reconsent"
            )
        return record

    async def _rotating(
        self,
        root: Grant,
        fresh: Callable[[CustodyRecord], Optional[IdpToken]],
        do: Callable[[CustodyRecord], Awaitable[tuple[IdpToken, dict[str, Any]]]],
    ) -> IdpToken:
        """One rotation of the refresh token, exclusive across workers and
        crash-safe (see ``custody``): in-process callers share one flight; across
        processes a lease decides; whoever loses waits and then finds the
        winner's result already in custody (``fresh``)."""
        return await self._single_flight(
            f"{root.id}|rot", lambda: self._rotate_leased(root, fresh, do)
        )

    async def _rotate_leased(
        self,
        root: Grant,
        fresh: Callable[[CustodyRecord], Optional[IdpToken]],
        do: Callable[[CustodyRecord], Awaitable[tuple[IdpToken, dict[str, Any]]]],
    ) -> IdpToken:
        waited_ms = 0
        lease: Optional[RefreshLease] = None
        while lease is None:
            record = self._need_record(root)
            hit = fresh(record)
            if hit is not None:
                return hit
            try:
                lease = self.custody.begin_refresh(
                    root.id, root.principal, self.worker_id
                )
            except KeyError:
                raise IdpError(
                    "invalid_grant", "no credential in custody", 400, "needs_reconsent"
                ) from None
            if lease is None:
                if waited_ms > self.custody.lease_ms + 5_000:
                    raise IdpError(
                        "temporarily_unavailable",
                        "another worker holds the refresh",
                        0,
                        "unavailable",
                    )
                await asyncio.sleep(self.refresh_poll_s)
                waited_ms += max(1, int(self.refresh_poll_s * 1000))
        try:
            token, changes = await do(self._need_record(root))
        except BaseException:
            self.custody.abort_refresh(lease, root.principal)
            raise
        if not self.custody.commit_refresh(lease, root.principal, **changes):
            raise IdpError(
                "access_denied", "the grant changed during the refresh", 0, "revoked"
            )
        return token

    async def _single_flight(self, key: str, fn: Callable[[], Awaitable[Any]]) -> Any:
        """Parallel calls never spend a rotating refresh token twice."""
        current = self._inflight.get(key)
        if current is not None:
            return await asyncio.shield(current)
        future: asyncio.Future[Any] = asyncio.ensure_future(fn())
        self._inflight[key] = future
        try:
            return await future
        finally:
            self._inflight.pop(key, None)

    def _headers(
        self,
        conn: OboConnector,
        token: str,
        token_type: str,
        method: str,
        url: str,
    ) -> dict[str, str]:
        if token_type.lower() == "dpop":
            signer = conn.idp.dpop
            if signer is None:
                raise OboError("upstream_error", "DPoP-bound token but no DPoP signer")
            return {
                "Authorization": f"DPoP {token}",
                "DPoP": signer.proof(
                    method, url, now_s=self._now_s(), access_token=token
                ),
            }
        return {"Authorization": f"Bearer {token}"}

    def _drop_cache(self, grant_id: str) -> None:
        ids = {grant_id, *(g.id for g in self.grants.descendants(grant_id))}
        for key in [k for k in self._cache if k.split("|", 1)[0] in ids]:
            del self._cache[key]

    # ---------- audit ----------

    def _record(
        self,
        call_id: str,
        phase: str,
        grant: Grant,
        jti: str,
        ph: str,
        parts: Any,
        method: str,
    ) -> OboAuditRecord:
        return OboAuditRecord(
            ts_ms=self._now_ms(),
            phase=phase,
            call_id=call_id,
            tenant=grant.principal.tenant,
            principal=grant.principal.user,
            actor=grant.actor.agent,
            connector=grant.connector,
            grant_id=grant.id,
            mode=grant.mode.value,
            method=method,
            host=parts.netloc.lower() if parts else "",
            payload_hash=ph,
            capability_jti=jti,
        )

    async def _safe_append(self, record: OboAuditRecord) -> None:
        try:
            await self.audit.append(record)
        except Exception:
            pass  # the intent record exists; a failed result write is not fatal

    async def _deny(
        self,
        call_id: str,
        code: str,
        message: str,
        claims: Optional[CapabilityClaims] = None,
        grant: Optional[Grant] = None,
        ph: str = "",
        parts: Any = None,
    ) -> OboError:
        if grant is not None and claims is not None:
            record = self._record(call_id, "intent", grant, claims.jti, ph, parts, "")
            await self._safe_append(
                dataclasses.replace(record, outcome="denied", code=code, detail=message)
            )
        return OboError(code, message)


def _reg_to_dict(r: TenantRegistration) -> dict[str, Any]:
    return {
        "tenant": r.tenant,
        "connector": r.connector,
        "scopes": sorted(r.scopes),
        "hosts": sorted(r.hosts),
        "methods": sorted(r.methods),
        "max_budget": r.max_budget,
        "max_ttl_ms": r.max_ttl_ms,
        "max_depth": r.max_depth,
    }


def _reg_from_dict(d: dict[str, Any]) -> TenantRegistration:
    return TenantRegistration(
        tenant=d["tenant"],
        connector=d["connector"],
        scopes=frozenset(d["scopes"]),
        hosts=frozenset(d["hosts"]),
        methods=frozenset(d["methods"]),
        max_budget=int(d["max_budget"]),
        max_ttl_ms=int(d["max_ttl_ms"]),
        max_depth=int(d["max_depth"]),
    )


def _state_code(grant: Grant, why: str) -> str:
    if why == "expired":
        return "grant_expired"
    if "needs_reconsent" in why:
        return "needs_reconsent"
    if "revoked" in why:
        return "revoked"
    return "grant_not_active"


__all__ = [
    "Authorization",
    "MemoryOboAudit",
    "OboAuditSink",
    "OboBroker",
    "OboConnector",
    "READ_METHODS",
    "RoutineRegistry",
    "TenantRegistration",
]
