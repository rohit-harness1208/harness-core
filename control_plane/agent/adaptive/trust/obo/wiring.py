"""Build the OBO broker from settings (off by default).

``ADAPTIVE_TRUST_OBO_CONFIG`` is JSON (read by ``control_plane.config``, never
here; it holds client secrets, so it is a secret setting):

    {"connectors": {"<host>": {
        "mode": "obo_exchange",            # or "user_oauth"
        "token_endpoint": "https://login.example.com/oauth2/v2.0/token",
        "client_id": "...",
        "client_secret": "..."             # or "client_key_pem" (private_key_jwt)
        "revocation_endpoint": "...",      # optional (RFC 7009)
        "assertion_audience": "...",       # optional, default the token endpoint
        "dpop": true,                      # optional (RFC 9449)
        "audience": {"https://api.example.com": "api://app-id"},
        "read_scopes": ["records.read"], "write_scopes": ["records.write"],
        "bind_writes": true}},
     "registrations": [{"tenant": "...", "connector": "<host>",
        "scopes": [...], "hosts": [...], "methods": ["GET", "POST"],
        "max_budget": 1000, "max_ttl_seconds": 86400, "max_depth": 1}]}

``ADAPTIVE_TRUST_OBO_KMS_KEY`` is a base64 32-byte master key for ``LocalKms``;
a deployment with a real KMS passes its own ``KmsPort`` instead.
"""

from __future__ import annotations

import base64
import json
from typing import Callable, Optional

import httpx
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from control_plane.agent.adaptive.ports import Clock, IdGen
from control_plane.agent.adaptive.trust.obo.broker import (
    MemoryOboAudit,
    OboAuditSink,
    OboBroker,
    OboConnector,
    TenantRegistration,
)
from control_plane.agent.adaptive.trust.obo.custody import (
    KmsPort,
    LocalKms,
    TokenCustody,
)
from control_plane.agent.adaptive.trust.obo.dpop import DpopSigner
from control_plane.agent.adaptive.trust.obo.exchanger import OboBrokerExchanger
from control_plane.agent.adaptive.trust.obo.idp import IdpClient
from control_plane.agent.adaptive.trust.obo.jose import SigningKey
from control_plane.agent.adaptive.trust.obo.types import AuthMode


def build_obo(
    raw_config: Optional[str],
    raw_kms_key: Optional[str],
    clock: Clock,
    ids: IdGen,
    *,
    audit: Optional[OboAuditSink] = None,
    kms: Optional[KmsPort] = None,
    http: Optional[httpx.AsyncClient] = None,
    on_change: Optional[Callable] = None,
) -> OboBrokerExchanger:
    config = json.loads(raw_config or "{}")
    kms = kms or LocalKms(base64.b64decode(raw_kms_key) if raw_kms_key else None)
    custody = TokenCustody(kms, clock.now_ms)
    connectors: dict[str, OboConnector] = {}
    for host, entry in config.get("connectors", {}).items():
        key = None
        if entry.get("client_key_pem"):
            key = SigningKey(
                load_pem_private_key(entry["client_key_pem"].encode(), None)  # type: ignore[arg-type]
            )
        idp = IdpClient(
            token_endpoint=entry["token_endpoint"],
            client_id=entry["client_id"],
            client_secret=entry.get("client_secret", ""),
            client_key=key,
            revocation_endpoint=entry.get("revocation_endpoint", ""),
            assertion_audience=entry.get("assertion_audience", ""),
            dpop=DpopSigner() if entry.get("dpop") else None,
            now_s=lambda: clock.now_ms() / 1000.0,
            http=http,
        )
        connectors[host] = OboConnector(
            mode=AuthMode(entry.get("mode", "obo_exchange")),
            idp=idp,
            audience=dict(entry.get("audience", {})),
            read_scopes=tuple(entry.get("read_scopes", ())),
            write_scopes=tuple(entry.get("write_scopes", ())),
            bind_writes=bool(entry.get("bind_writes", True)),
        )
    broker = OboBroker(
        clock=clock,
        ids=ids,
        custody=custody,
        connectors=connectors,
        audit=audit or MemoryOboAudit(),
        on_change=on_change,
    )
    for reg in config.get("registrations", []):
        broker.admin_register(
            TenantRegistration(
                tenant=reg["tenant"],
                connector=reg["connector"],
                scopes=frozenset(reg.get("scopes", ())),
                hosts=frozenset(reg.get("hosts", ())),
                methods=frozenset(reg.get("methods", ("GET",))),
                max_budget=int(reg.get("max_budget", 1000)),
                max_ttl_ms=int(reg.get("max_ttl_seconds", 86_400)) * 1000,
                max_depth=int(reg.get("max_depth", 1)),
            )
        )
    return OboBrokerExchanger(broker)


__all__ = ["build_obo"]
