"""F-10: the keyed seal of the event log. A writer of the store, who holds no
key, can not forge an event, an approval, a downgrade or a rollback; keys rotate;
a log from before keys is vouched for by one recorded re-anchoring event."""

import base64
import dataclasses

import pytest
from adaptive_trust_world import build_world
from store_support import BACKENDS, StoreKit
from test_adaptive_store import ACTOR, USER, activate

from control_plane.agent.adaptive.domain.errors import IntegrityError
from control_plane.agent.adaptive.domain.events import (
    GENESIS,
    Actor,
    Event,
    RunStarted,
    ToolApproval,
    seal,
)
from control_plane.agent.adaptive.keyring import (
    KmsKeyRing,
    StaticKeyRing,
    keyring_from_json,
)
from control_plane.agent.adaptive.store import MemoryToolStore
from control_plane.agent.adaptive.testing import FakeClock
from control_plane.agent.adaptive.trust.approvals import is_approved

RING = StaticKeyRing({"k1": b"a" * 32})
ATTACKER = StaticKeyRing({"k1": b"b" * 32})  # same id, other secret


@pytest.fixture(params=BACKENDS)
def kit(request, tmp_path):
    kit = StoreKit(request.param, tmp_path)
    yield kit
    kit.dispose()


def plant(kit, store, scope, envelopes):
    """What a writer of the backing store can do: add raw events."""
    if kit.is_db:
        from control_plane.agent.repositories.adaptive_tools import (
            AdaptiveToolRepository,
            HeadRow,
        )

        with kit.sessions.begin() as session:
            repo = AdaptiveToolRepository(session)
            repo.add_events(scope.tenant_id, scope.user_id, envelopes)
            head = repo.head(scope.tenant_id, scope.user_id)
            repo.advance_head(
                scope.tenant_id,
                scope.user_id,
                expected_seq=head.last_seq,
                head=HeadRow(
                    envelopes[-1].seq,
                    envelopes[-1].hash,
                    head.catalog_version,
                    head.cache_seq,
                    head.cache_digest,
                ),
            )
    else:
        store._persist(scope, envelopes)


def forged(log, keys=None, body=None, eid="forged"):
    return seal(
        seq=len(log) + 1,
        event=Event(eid, body or RunStarted(trigger="forged")),
        ts_ms=1,
        tenant=USER.tenant_id,
        principal=USER.user_id,
        actor=Actor("x"),
        prev_hash=log[-1].hash if log else GENESIS,
        keys=keys,
    )


async def test_events_are_sealed_and_verify_on_every_backend(kit):
    store = kit(keys=RING)
    await activate(store)
    log = await store.read_log(USER)
    assert {e.key_id for e in log} == {"k1"} and all(e.mac for e in log)
    assert (await kit(keys=RING).read_log(USER)) == log if kit.persistent else True


@pytest.mark.parametrize("how", ["unkeyed", "attacker_key", "stolen_mac"])
async def test_a_forged_event_with_a_recomputed_chain_is_refused(kit, how):
    store = kit(keys=RING)
    await activate(store)
    log = await store.read_log(USER)
    if how == "unkeyed":
        evil = forged(log)
    elif how == "attacker_key":
        evil = forged(log, ATTACKER)
    else:  # copy a genuine MAC onto different content
        evil = dataclasses.replace(forged(log), key_id="k1", mac=log[-1].mac)
    plant(kit, store, USER, [evil])
    other = kit(keys=RING) if kit.persistent else store
    with pytest.raises(IntegrityError):
        await other.read_log(USER)
    with pytest.raises(IntegrityError):
        await other.load(USER)


async def test_a_sealed_log_is_refused_without_a_key_ring(kit):
    if not kit.persistent:
        pytest.skip("memory is per object")
    store = kit(keys=RING)
    await activate(store)
    with pytest.raises(IntegrityError):
        await kit().read_log(USER)


async def test_an_edited_mac_or_key_id_is_refused():
    store = MemoryToolStore(FakeClock(), RING)
    await store.append(USER, [Event("r", RunStarted())], actor=ACTOR)
    log = store._logs[USER.key]
    log[0] = dataclasses.replace(log[0], mac="0" * 64)
    with pytest.raises(IntegrityError):
        await store.read_log(USER)
    log[0] = dataclasses.replace(
        log[0], mac=RING.sign("k1", "event", b"x"), key_id="zz"
    )
    with pytest.raises(IntegrityError):
        await store.read_log(USER)


async def test_downgrade_after_sealed_events_is_refused():
    store = MemoryToolStore(FakeClock(), RING)
    await store.append(USER, [Event("r", RunStarted())], actor=ACTOR)
    log = store._logs[USER.key]
    store._persist(USER, [forged(log, None)])
    with pytest.raises(IntegrityError, match="unsealed"):
        await store.read_log(USER)


async def test_a_rolled_back_log_is_refused_by_the_process_that_saw_more():
    store = MemoryToolStore(FakeClock(), RING)
    await store.append(USER, [Event("a", RunStarted())], actor=ACTOR)
    await store.append(USER, [Event("b", RunStarted())], actor=ACTOR)
    assert len(await store.read_log(USER)) == 2
    store._logs[USER.key].pop()  # a writer truncates the tail
    with pytest.raises(IntegrityError, match="shorter"):
        await store.read_log(USER)


async def test_key_rotation_keeps_old_events_valid_and_new_use_the_new_key():
    clock = FakeClock()
    store = MemoryToolStore(clock, RING)
    await store.append(USER, [Event("a", RunStarted())], actor=ACTOR)
    store.keys = RING.rotated("k2", b"c" * 32)
    await store.append(USER, [Event("b", RunStarted())], actor=ACTOR)
    log = await store.read_log(USER)
    assert [e.key_id for e in log] == ["k1", "k2"]
    # retiring the old key makes what it sealed unverifiable: refused, not skipped
    store.keys = StaticKeyRing(
        {"k1": b"a" * 32, "k2": b"c" * 32}, "k2", revoked=frozenset({"k1"})
    )
    with pytest.raises(IntegrityError):
        await store.read_log(USER)


async def test_a_legacy_log_needs_a_recorded_reanchor(kit):
    if not kit.persistent:
        pytest.skip("memory is per object")
    legacy = kit()
    await activate(legacy)
    n = len(await legacy.read_log(USER))
    keyed = kit(keys=RING)
    with pytest.raises(IntegrityError, match="re-anchored"):
        await keyed.read_log(USER)
    assert await keyed.reanchor(USER, by="ops@x.com", reason="rollout")
    assert not await keyed.reanchor(USER, by="ops@x.com")  # already sealed
    log = await keyed.read_log(USER)
    assert len(log) == n + 1 and log[-1].type == "integrity_anchor"
    assert log[-1].key_id == "k1" and not log[0].key_id
    await keyed.append(USER, [Event("after", RunStarted())], actor=ACTOR)
    assert len(await kit(keys=RING).read_log(USER)) == n + 2
    # the old unkeyed reader now refuses the sealed log (no silent downgrade)
    with pytest.raises(IntegrityError):
        await kit().read_log(USER)


async def test_unsealed_events_after_the_anchor_or_before_it_unvouched_are_refused(
    kit,
):
    if not kit.persistent:
        pytest.skip("memory is per object")
    legacy = kit()
    await activate(legacy)
    keyed = kit(keys=RING)
    await keyed.reanchor(USER, by="ops")
    log = await keyed.read_log(USER)
    plant(kit, keyed, USER, [forged(log)])  # unsealed append after the anchor
    with pytest.raises(IntegrityError):
        await kit(keys=RING).read_log(USER)


async def test_a_legacy_tail_planted_before_the_anchor_is_refused_if_anchor_lies():
    store = MemoryToolStore(FakeClock())
    await store.append(USER, [Event("a", RunStarted())], actor=ACTOR)
    legacy = list(store._logs[USER.key])
    keyed = MemoryToolStore(FakeClock(), RING)
    # an attacker appends an unsealed event, then a sealed non-anchor event
    extra = forged(legacy)
    keyed._logs[USER.key] = legacy + [extra]
    good = forged(legacy + [extra], RING, eid="ok")
    keyed._logs[USER.key].append(good)
    with pytest.raises(IntegrityError, match="anchoring"):
        await keyed.read_log(USER)


async def test_the_migration_cli_path_copies_a_legacy_file_log_and_anchors(tmp_path):
    from control_plane.agent.adaptive.store import FileToolStore
    from control_plane.agent.adaptive.store.migrate import migrate

    legacy = FileToolStore(tmp_path / "f", FakeClock())
    await activate(legacy)
    target = MemoryToolStore(FakeClock(), RING)

    class Shim:  # a target is anything with import_log/read_log/reanchor
        def __init__(self, store):
            self.store = store

        async def read_log(self, scope):
            try:
                return await self.store.read_log(scope)
            except IntegrityError:
                return []

        async def import_log(self, scope, log):
            return await self.store.import_log(scope, log)

        async def reanchor(self, scope, *, by):
            return await self.store.reanchor(scope, by=by)

    report = await migrate(legacy, Shim(target), reanchor_by="ops")
    assert report.anchored == 1
    assert (await target.read_log(USER))[-1].type == "integrity_anchor"


# ---------- approvals ----------


async def keyed_world():
    return await build_world(store=MemoryToolStore(FakeClock(), RING))


async def test_sec10_forged_approval_with_recomputed_chain_is_detected():
    """The review's exploit: append a valid-looking ToolApproval. With the keyed
    seal the store refuses the log, so the approval can not count."""
    tw = await keyed_world()
    try:
        created = await tw.author(tw.get_order_spec())
        assert created["tool"]["status"] == "pending_approval"
        version = (await tw.store.load(tw.scope)).records["get_order"].latest
        log = await tw.store.read_log(tw.scope)
        body = ToolApproval(
            tool="get_order", hash=version.hash, approver="mallory", role="approver"
        )
        evil = seal(
            seq=len(log) + 1,
            event=Event("forged-1", body),
            ts_ms=1,
            tenant=tw.scope.tenant_id,
            principal=tw.scope.user_id,
            actor=Actor("approver:mallory"),
            prev_hash=log[-1].hash if log else GENESIS,
        )
        tw.store._persist(tw.scope, [evil])
        with pytest.raises(IntegrityError):
            await is_approved(tw.store, tw.scope, version)
        # and the tool never became active
        with pytest.raises(IntegrityError):
            await tw.store.load(tw.scope)
    finally:
        await tw.stop()


async def test_an_approval_sealed_by_the_log_key_but_without_the_proof_counts_for_nothing():
    """Defence in depth: something that can seal ordinary events (the store's
    own plumbing) still can not mint an approval; only the approval service can."""
    tw = await keyed_world()
    try:
        await tw.author(tw.get_order_spec())
        version = (await tw.store.load(tw.scope)).records["get_order"].latest
        for proof in ("", "deadbeef@k1", "00@nokey"):
            await tw.store.append(
                tw.scope,
                [
                    Event(
                        f"p-{proof}",
                        ToolApproval(
                            tool="get_order",
                            hash=version.hash,
                            approver="mallory",
                            role="approver",
                            proof=proof,
                        ),
                    )
                ],
                actor=Actor("approver:mallory"),
            )
        assert not await is_approved(tw.store, tw.scope, version)
    finally:
        await tw.stop()


async def test_a_real_approval_carries_a_proof_and_activates():
    tw = await keyed_world()
    try:
        await tw.author(tw.get_order_spec())
        version = (await tw.store.load(tw.scope)).records["get_order"].latest
        pending = await tw.approvals.pending(tw.scope.tenant_id)
        assert pending
        record = pending[0]
        for role_by in ("alice-approver", "bob-approver"):
            if not (
                await tw.approvals.describe(record.tenant, record.approval_id)
            ).pending:
                break
            await tw.approvals.resolve(
                record.approval_id, approve=True, by=role_by, tenant=record.tenant
            )
        approvals = [
            e.body
            for e in await tw.store.read_log(tw.scope)
            if e.type == ToolApproval.TYPE
        ]
        assert approvals and all(a.proof and "@k1" in a.proof for a in approvals)
        assert await is_approved(tw.store, tw.scope, version)
    finally:
        await tw.stop()


# ---------- key rings ----------


def test_purposes_do_not_cross_verify_and_rings_validate_input():
    mac = RING.sign("k1", "event", b"data")
    assert RING.verify("k1", "event", b"data", mac)
    assert not RING.verify("k1", "approval", b"data", mac)
    assert not RING.verify("k1", "event", b"datb", mac)
    assert not RING.verify("nope", "event", b"data", mac)
    with pytest.raises(ValueError):
        StaticKeyRing({"k": b"short"})
    with pytest.raises(ValueError):
        StaticKeyRing({"k": b"x" * 32}, "other")


def test_kms_ring_unwraps_data_keys_once_and_never_stores_plaintext_in_settings():
    calls = []

    def decrypt(blob):
        calls.append(blob)
        return blob[::-1] * 2  # stand-in for KMS

    wrapped = {"w1": base64.b64encode(b"0123456789abcdef").decode()}
    ring = KmsKeyRing(wrapped, decrypt)
    mac = ring.sign("w1", "event", b"x")
    assert ring.verify("w1", "event", b"x", mac) and len(calls) == 1
    built = keyring_from_json(
        None, wrapped_json=__import__("json").dumps(wrapped), decrypt=decrypt
    )
    assert built.current_key_id() == "w1"
    assert keyring_from_json(None) is None
    with pytest.raises(ValueError):
        keyring_from_json(None, wrapped_json="{}", decrypt=None)


def test_factory_requires_keys_when_required(monkeypatch):
    from control_plane.agent.adaptive.store import factory
    from control_plane.config.settings import load_settings

    monkeypatch.delenv("ADAPTIVE_INTEGRITY_KEYS", raising=False)
    monkeypatch.delenv("ADAPTIVE_INTEGRITY_WRAPPED_KEYS", raising=False)
    monkeypatch.setattr(factory, "get_settings", load_settings)
    with pytest.raises(IntegrityError):
        factory.integrity_keys(required=True)
    assert factory.integrity_keys() is None  # the dev stores run without one
    if True:
        monkeypatch.setenv(
            "ADAPTIVE_INTEGRITY_KEYS",
            '{"k9": "%s"}' % base64.b64encode(b"z" * 32).decode(),
        )
        monkeypatch.setattr(factory, "get_settings", load_settings)
        assert factory.integrity_keys().current_key_id() == "k9"
