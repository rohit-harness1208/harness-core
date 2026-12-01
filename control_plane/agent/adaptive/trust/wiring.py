"""Build the trust layer from the deployment's settings (off by default).

Returns ``None`` unless ``adaptive_trust.enabled``. Credentials come from
``ADAPTIVE_TRUST_CREDENTIALS`` (read by ``control_plane.config``, never by this
package) and live only in the broker's ``SecretSource``. The draft sandbox is
the Docker adapter: no docker or image means external tools fail closed.
"""

from __future__ import annotations

import json
from typing import Optional

from control_plane.agent.adaptive.ports import Clock, IdGen, ToolStore
from control_plane.agent.adaptive.trust.adapters import (
    HttpxUpstream,
    PlainHttpUpstream,
    StaticSecrets,
    StoreAudit,
    SystemResolver,
)
from control_plane.agent.adaptive.trust.approvals import (
    ApprovalService,
    InMemoryToolApprovalStore,
)
from control_plane.agent.adaptive.trust.broker import BrokerPolicy, HostBroker
from control_plane.agent.adaptive.trust.db import (
    DbOutcomeLedger,
    DbToolApprovalStore,
    DurableExpiryClock,
)
from control_plane.agent.adaptive.trust.ports import (
    CredentialSpec,
    OutcomeLedger,
    ToolApprovalStore,
)
from control_plane.agent.adaptive.trust.services import TrustServices
from control_plane.agent.adaptive.trust.writes import InMemoryOutcomeLedger, WriteGuard
from control_plane.config.settings import AdaptiveTrustSettings
from control_plane.connectors.sandbox.docker_draft import DockerDraftSandbox


def load_secrets(raw: Optional[str]) -> StaticSecrets:
    secrets = StaticSecrets()
    if not raw:
        return secrets
    for name, entry in json.loads(raw).items():
        secrets.add(
            CredentialSpec(
                name=name,
                hosts=tuple(entry["hosts"]),
                header=entry.get("header", "Authorization"),
                scheme=entry.get("scheme", "Bearer"),
                obo=bool(entry.get("obo", False)),
                audience=entry.get("audience", ""),
            ),
            entry.get("value", ""),
        )
    return secrets


def build_state(
    kind: str, clock: Clock
) -> tuple[ToolApprovalStore, OutcomeLedger, Clock]:
    """Approval store, outcome ledger and the clock expiry reads, by
    ``adaptive_trust.state_store``: ``memory`` (process only; expiry on the raw
    monotonic clock) or ``db`` (durable; expiry on the restart-safe time base)."""
    if kind == "db":
        stores: list = []
        expiry = DurableExpiryClock(
            clock, lambda: max(s.high_water_ms() for s in stores)
        )
        approvals = DbToolApprovalStore(expiry)
        ledger = DbOutcomeLedger(expiry)
        stores += [approvals, ledger]
        return approvals, ledger, expiry
    if kind != "memory":
        raise ValueError(f"unknown adaptive_trust.state_store {kind!r}")
    return InMemoryToolApprovalStore(), InMemoryOutcomeLedger(), clock


def _build_obo(
    settings: AdaptiveTrustSettings, clock: Clock, ids: IdGen, store: ToolStore
):
    if not settings.obo_enabled:
        return None
    from control_plane.agent.adaptive.trust.obo.streams import DbStreams
    from control_plane.agent.adaptive.trust.obo.wiring import build_obo

    # durable grants, custody, registrations and consent: with state_store=db
    # every one is a keyed, hash-chained stream (O1-O4); memory keeps them in
    # the process
    streams = (
        DbStreams(clock.now_ms, getattr(store, "keys", None))
        if settings.state_store == "db"
        else None
    )

    return build_obo(
        settings.obo_config.get_secret_value() if settings.obo_config else None,
        settings.obo_kms_key.get_secret_value() if settings.obo_kms_key else None,
        clock,
        ids,
        streams=streams,
        xaa_enabled=settings.obo_xaa_enabled,
    )


def build_trust(
    settings: AdaptiveTrustSettings, store: ToolStore, clock: Clock, ids: IdGen
) -> Optional[TrustServices]:
    if not settings.enabled:
        return None
    secrets = load_secrets(
        settings.credentials.get_secret_value() if settings.credentials else None
    )
    policy = BrokerPolicy(
        allowed_hosts=frozenset(settings.allowed_hosts),
        allow_private=settings.allow_private_hosts,
        rate_per_minute=settings.rate_per_minute,
    )
    audit = StoreAudit(store, ids)
    # one time source for approvals, the broker, the guard and OBO: the
    # restart-safe expiry clock (the raw clock itself when state is in memory)
    approval_store, ledger, clock = build_state(settings.state_store, clock)
    broker = HostBroker(
        secrets=secrets,
        upstream=PlainHttpUpstream()
        if settings.allow_private_hosts
        else HttpxUpstream(),
        resolver=SystemResolver(),
        audit=audit,
        clock=clock,
        policy=policy,
        obo=_build_obo(settings, clock, ids, store),
    )
    return TrustServices(
        store=store,
        approvals=ApprovalService(
            store=store,
            approvals=approval_store,
            clock=clock,
            ids=ids,
            ttl_ms=settings.approval_ttl_seconds * 1000,
        ),
        broker=broker,
        guard=WriteGuard(broker=broker, ledger=ledger, audit=audit),
        draft=DockerDraftSandbox(image=settings.sandbox_image),
        secrets=secrets,
        policy=policy,
        ledger=ledger,
        clock=clock,
        ids=ids,
        max_requests=settings.max_requests_per_call,
    )


__all__ = ["build_state", "build_trust", "load_secrets"]
