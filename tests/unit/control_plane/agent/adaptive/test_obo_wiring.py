"""Off by default; configured from settings; restart keeps grants and custody."""

import base64
import json

from obo_world import READ, TENANT, USER, build_harness

from control_plane.agent.adaptive.store import MemoryToolStore
from control_plane.agent.adaptive.testing import FakeClock, SequentialIds
from control_plane.agent.adaptive.trust.obo.broker import (
    MemoryOboAudit,
    OboBroker,
)
from control_plane.agent.adaptive.trust.obo.custody import LocalKms, TokenCustody
from control_plane.agent.adaptive.trust.obo.exchanger import OboBrokerExchanger
from control_plane.agent.adaptive.trust.obo.wiring import build_obo
from control_plane.agent.adaptive.trust.wiring import build_trust
from control_plane.config.settings import AdaptiveTrustSettings


def test_obo_is_off_by_default():
    settings = AdaptiveTrustSettings()
    assert settings.obo_enabled is False and settings.obo_config is None
    off = AdaptiveTrustSettings(ADAPTIVE_TRUST_ENABLED="false")
    clock = FakeClock()
    assert build_trust(off, MemoryToolStore(clock), clock, SequentialIds()) is None


def test_build_obo_reads_connectors_and_admin_registrations():
    config = {
        "connectors": {
            "crm.example.com": {
                "mode": "obo_exchange",
                "token_endpoint": "https://login.example.com/token",
                "client_id": "app",
                "client_secret": "s3cret-value",
                "dpop": True,
                "audience": {"https://crm.example.com": "api://crm"},
                "read_scopes": [READ],
            }
        },
        "registrations": [
            {
                "tenant": TENANT,
                "connector": "crm.example.com",
                "scopes": [READ],
                "hosts": ["crm.example.com"],
                "methods": ["GET"],
                "max_budget": 5,
            }
        ],
    }
    key = base64.b64encode(b"k" * 32).decode()
    exchanger = build_obo(json.dumps(config), key, FakeClock(), SequentialIds())
    assert isinstance(exchanger, OboBrokerExchanger)
    broker = exchanger.broker
    assert (TENANT, "crm.example.com") in broker.registrations
    conn = broker.connectors["crm.example.com"]
    assert conn.idp.dpop is not None and "s3cret-value" not in repr(conn.idp)


async def test_a_restart_keeps_grants_and_custody_but_needs_the_same_kms_key():
    h = await build_harness(dpop=False)
    try:
        grant = await h.consent()
        snap = json.loads(json.dumps(h.broker.snapshot()))
        token = h.broker.custody.get(grant.id, h.principal).refresh_token
        assert token not in json.dumps(snap)

        def fresh(kms):
            return OboBroker(
                clock=h.clock,
                ids=SequentialIds("x"),
                custody=TokenCustody(kms, h.clock.now_ms),
                connectors=h.broker.connectors,
                audit=MemoryOboAudit(),
            )

        same = fresh(h.kms)
        same.restore(snap)
        restored = same.grants.get(grant.id)
        assert restored == grant and restored.principal.user == USER
        assert same.custody.get(grant.id, h.principal).refresh_token == token
        other = fresh(LocalKms())
        other.restore(snap)
        assert other.custody.get(grant.id, h.principal) is None  # wrong key: closed
    finally:
        await h.stop()
