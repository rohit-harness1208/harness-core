"""Review of the store layer (``store/db.py`` and its repository): no SQL string
building, no cross-scope reads, scope identifiers that can not forge another scope's
key, and concurrent writers serialised per scope."""

import asyncio

import pytest
from store_support import BACKENDS, StoreKit
from test_adaptive_store import ACTOR, USER, activate

from control_plane.agent.adaptive.domain.errors import AdaptiveError
from control_plane.agent.adaptive.domain.events import Event, RunStarted
from control_plane.agent.adaptive.domain.scope import Scope


@pytest.fixture(params=BACKENDS)
def kit(request, tmp_path):
    kit = StoreKit(request.param, tmp_path)
    yield kit
    kit.dispose()


@pytest.mark.parametrize(
    "tenant,user",
    [
        ("t'; DROP TABLE adaptive_tool_events;--", "u"),
        ("t", "u' OR '1'='1"),
        ("t", "*"),  # the tenant-wide key of the database store
        ("t/..", "u"),
        ("t", "u\x00x"),
        ("t", "u\n"),
        ("", "u"),
        ("t", "a" * 500),
    ],
)
def test_hostile_scope_identifiers_never_reach_a_store(tenant, user):
    with pytest.raises((AdaptiveError, ValueError)):
        Scope(tenant, user)


async def test_sql_metacharacters_in_event_ids_are_data_not_syntax(kit):
    store = kit()
    evil = "e'); DELETE FROM adaptive_tool_events; --"
    await store.append(USER, [Event(evil, RunStarted())], actor=ACTOR)
    other = Scope("t2", "u2")
    await store.append(other, [Event(evil, RunStarted())], actor=ACTOR)
    # same id in two scopes does not collide; each log has exactly its own event
    assert [e.id for e in await store.read_log(USER)] == [evil]
    assert [e.id for e in await store.read_log(other)] == [evil]
    # replaying the id is idempotent, not a new row, and never reads the other scope
    again = await store.append(USER, [Event(evil, RunStarted())], actor=ACTOR)
    assert again[0].tenant == USER.tenant_id and len(await store.read_log(USER)) == 1


async def test_one_scope_never_sees_anothers_tools_or_log(kit):
    store = kit()
    await activate(store, USER, text="mine")
    other = Scope("t1", "u2")  # same tenant, other user
    stranger = Scope("t9", "u1")  # same user id, other tenant
    for scope in (other, stranger):
        assert (await store.load(scope)).records == {}
        assert await store.read_log(scope) == []
    tenant_wide = USER.tenant_scope()
    assert (await store.load(tenant_wide)).records == {}


async def test_concurrent_writers_are_serialised_per_scope(kit):
    store = kit()
    results = await asyncio.gather(
        *(
            store.append(USER, [Event(f"c{i}", RunStarted())], actor=ACTOR)
            for i in range(12)
        ),
        return_exceptions=True,
    )
    errors = [r for r in results if isinstance(r, Exception)]
    assert all(isinstance(e, AdaptiveError) for e in errors)  # only conflicts
    log = await store.read_log(USER)
    assert [e.seq for e in log] == list(range(1, len(log) + 1))
    assert len(log) + len(errors) == 12 and len({e.id for e in log}) == len(log)
