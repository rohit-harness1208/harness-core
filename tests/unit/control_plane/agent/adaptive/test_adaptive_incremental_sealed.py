"""Incremental verification (registry scale) together with the keyed seal: the
same results as full verification, the sealing state carries across the trusted
prefix, and a forged tail is still refused."""

import dataclasses

import pytest
from test_adaptive_store import ACTOR, USER

from control_plane.agent.adaptive.domain.errors import IntegrityError
from control_plane.agent.adaptive.domain.events import Event, RunStarted, verify_chain
from control_plane.agent.adaptive.keyring import StaticKeyRing
from control_plane.agent.adaptive.store import MemoryToolStore
from control_plane.agent.adaptive.testing import FakeClock

RING = StaticKeyRing({"k1": b"a" * 32})


async def fill(store, n, start=0):
    for i in range(start, start + n):
        await store.append(USER, [Event(f"e{i}", RunStarted())], actor=ACTOR)


@pytest.mark.parametrize("keys", [None, RING])
async def test_incremental_matches_full_verification(keys):
    store = MemoryToolStore(FakeClock(), keys, incremental=True)
    await fill(store, 5)
    await store.load(USER)  # trusts the prefix
    await fill(store, 3, start=5)
    log = await store.read_log(USER)
    assert len(log) == 8
    verify_chain(log, keys)  # the full check agrees


async def test_a_forged_tail_is_refused_even_after_the_prefix_is_trusted():
    store = MemoryToolStore(FakeClock(), RING, incremental=True)
    await fill(store, 3)
    await store.load(USER)
    log = store._logs[USER.key]
    # an unsealed event chained after the sealed ones (what a store writer can do)
    forged = dataclasses.replace(log[-1], seq=4, key_id="", mac="")
    log.append(forged)
    with pytest.raises(IntegrityError):
        await store.load(USER)
