"""What is specific to the database store: tamper detection on load, the
materialized fold cache (and that corrupting it self-heals), atomic rollback,
isolation in the tables, and the strict verification mode."""

import pytest
from sqlalchemy import text
from store_support import StoreKit
from test_adaptive_store import ACTOR, USER, activate, draft, make_version, move

from control_plane.agent.adaptive.domain.errors import (
    IllegalTransition,
    IntegrityError,
)
from control_plane.agent.adaptive.domain.events import Event, RunStarted
from control_plane.agent.adaptive.domain.projection import record_to_json
from control_plane.agent.adaptive.domain.scope import Scope


@pytest.fixture(params=["db_sqlite", "db_pg"])
def kit(request, tmp_path):
    kit = StoreKit(request.param, tmp_path)
    yield kit
    kit.dispose()


def sql(kit, statement, **params):
    with kit.engine.begin() as conn:
        return conn.execute(text(statement), params)


def scalar(kit, statement, **params):
    with kit.engine.begin() as conn:
        return conn.execute(text(statement), params).scalar_one()


class TestTamper:
    async def prepared(self, kit, **options):
        store = kit(**options)
        await activate(store)
        await store.append(USER, [Event("run", RunStarted())], actor=ACTOR)
        return store

    @pytest.mark.parametrize("verify", ["tail", "full"])
    async def test_an_edited_last_event_is_refused(self, kit, verify):
        store = await self.prepared(kit, verify=verify)
        sql(
            kit,
            'UPDATE adaptive_tool_events SET body_json = \'{"trigger":"evil"}\' '
            "WHERE seq = 4",
        )
        with pytest.raises(IntegrityError):
            await store.load(USER)
        with pytest.raises(IntegrityError):
            await store.read_log(USER)

    async def test_an_edited_old_event_is_refused_by_full_and_read_log(self, kit):
        store = await self.prepared(kit, verify="full")
        sql(
            kit,
            "UPDATE adaptive_tool_events SET body_json = replace(body_json, "
            "'my_tool', 'other_tool') WHERE seq = 1",
        )
        with pytest.raises(IntegrityError):
            await store.load(USER)
        with pytest.raises(IntegrityError):
            await kit().read_log(USER)  # the audit read always verifies the chain

    async def test_tail_mode_trusts_the_cache_until_the_log_is_read(self, kit):
        """Documented trade-off: a middle edit that keeps the head and cache
        consistent is not seen by the cheap path, but ``verify_scope`` (and any
        rebuild) catches it."""
        store = await self.prepared(kit)
        sql(
            kit,
            "UPDATE adaptive_tool_events SET ts_ms = ts_ms + 1 WHERE seq = 2",
        )
        await store.load(USER)  # fast path: head and cache agree
        with pytest.raises(IntegrityError):
            await store.verify_scope(USER)

    async def test_deleted_tail_dropped_head_and_edited_head_are_refused(self, kit):
        store = await self.prepared(kit)
        sql(kit, "DELETE FROM adaptive_tool_events WHERE seq = 4")
        with pytest.raises(IntegrityError):
            await store.load(USER)
        with pytest.raises(IntegrityError):
            await store.read_log(USER)

    async def test_deleted_head_with_events_is_refused(self, kit):
        store = await self.prepared(kit)
        sql(kit, "DELETE FROM adaptive_tool_heads")
        with pytest.raises(IntegrityError):
            await store.load(USER)
        with pytest.raises(IntegrityError):
            await store.append(USER, [Event("x", RunStarted())], actor=ACTOR)

    async def test_a_head_pointing_elsewhere_is_refused(self, kit):
        store = await self.prepared(kit)
        sql(kit, "UPDATE adaptive_tool_heads SET last_hash = :h", h="1" * 64)
        with pytest.raises(IntegrityError):
            await store.load(USER)

    async def test_a_head_with_the_wrong_catalog_version_is_refused(self, kit):
        store = await self.prepared(kit)
        sql(kit, "UPDATE adaptive_tool_heads SET catalog_version = 99, cache_seq = -1")
        with pytest.raises(IntegrityError):
            await store.load(USER)

    async def test_edited_code_in_a_stored_event_is_refused(self, kit):
        store = kit()
        v = make_version()
        await store.append(USER, [draft(v, "d1")], actor=ACTOR)
        sql(
            kit,
            "UPDATE adaptive_tool_events SET body_json = replace(body_json, "
            "'return', 'evil'), hash = :h",
            h="2" * 64,
        )
        with pytest.raises(IntegrityError):
            await store.load(USER)

    async def test_a_log_moved_to_another_scope_is_refused(self, kit):
        store = await self.prepared(kit)
        sql(kit, "UPDATE adaptive_tool_events SET user_key = 'u2'")
        sql(kit, "UPDATE adaptive_tool_heads SET user_key = 'u2'")
        with pytest.raises(IntegrityError):
            await store.read_log(Scope("t1", "u2"))
        with pytest.raises(IntegrityError):
            await store.load(Scope("t1", "u2"))


class TestCache:
    async def test_the_cache_is_written_with_the_events(self, kit):
        store = kit()
        v = await activate(store)
        assert scalar(kit, "SELECT count(*) FROM adaptive_tool_records") == 1
        head = sql(
            kit, "SELECT last_seq, cache_seq, catalog_version FROM adaptive_tool_heads"
        ).one()
        assert tuple(head) == (3, 3, 3)
        loaded = await store.load(USER)
        assert loaded.records["my_tool"].active == v

    async def test_a_warm_load_does_not_read_the_log(self, kit):
        store = kit()
        await activate(store)
        sql(
            kit,
            "UPDATE adaptive_tool_events SET body_json = '{}' WHERE seq = 1",
        )
        # The cheap path never reads event 1, so it still serves; a rebuild would refuse.
        assert "my_tool" in (await store.load(USER)).records
        with pytest.raises(IntegrityError):
            await kit(verify="full").load(USER)

    async def test_a_corrupt_cache_row_self_heals_from_the_log(self, kit):
        store = kit()
        v = await activate(store)
        good = scalar(kit, "SELECT record_json FROM adaptive_tool_records")
        sql(kit, "UPDATE adaptive_tool_records SET record_json = :t", t="not a record")
        assert (await store.load(USER)).records["my_tool"].active == v
        assert scalar(kit, "SELECT record_json FROM adaptive_tool_records") == good

    async def test_edited_code_in_the_cache_is_not_served(self, kit):
        store = kit()
        v = await activate(store)
        sql(
            kit,
            "UPDATE adaptive_tool_records SET record_json = replace(record_json, "
            "'return', 'evil')",
        )
        assert (await store.load(USER)).records["my_tool"].active == v

    async def test_a_missing_cache_is_rebuilt_on_read_and_on_write(self, kit):
        store = kit()
        v = await activate(store)
        sql(kit, "DELETE FROM adaptive_tool_records")
        assert (await store.load(USER)).records["my_tool"].active == v
        assert scalar(kit, "SELECT count(*) FROM adaptive_tool_records") == 1
        sql(kit, "DELETE FROM adaptive_tool_records")
        await store.append(USER, [move(v, "deleted", "del")], actor=ACTOR)
        rows = scalar(kit, "SELECT count(*) FROM adaptive_tool_records")
        assert rows == 1
        assert (await kit().load(USER)).records["my_tool"].state.value == "deleted"

    async def test_cache_text_equals_the_fold_of_the_log(self, kit):
        store = kit()
        await activate(store)
        (cached,) = [
            r[0] for r in sql(kit, "SELECT record_json FROM adaptive_tool_records")
        ]
        snapshot = await kit(verify="full").load(USER)
        assert cached == record_to_json(snapshot.records["my_tool"])


class TestTransactions:
    async def test_a_refused_append_stores_nothing_not_even_the_head(self, kit):
        store = kit()
        v = make_version()
        with pytest.raises(IllegalTransition):
            await store.append(
                USER, [draft(v, "d1"), move(v, "active", "a1")], actor=ACTOR
            )
        for table in ("events", "heads", "records"):
            assert scalar(kit, f"SELECT count(*) FROM adaptive_tool_{table}") == 0
        # a later good append starts at seq 1: nothing was burned
        await store.append(USER, [draft(v, "d1")], actor=ACTOR)
        assert [e.seq for e in await store.read_log(USER)] == [1]

    async def test_rows_carry_tenant_and_user_keys(self, kit):
        store = kit()
        await store.append(USER, [Event("a", RunStarted())], actor=ACTOR)
        await store.append(Scope("t1"), [Event("a", RunStarted())], actor=ACTOR)
        rows = sql(
            kit,
            "SELECT tenant_id, user_key, principal FROM adaptive_tool_events "
            "ORDER BY user_key",
        ).all()
        assert [tuple(r) for r in rows] == [("t1", "*", None), ("t1", "u1", "u1")]
        assert sorted(await store.scopes("t1"), key=lambda s: s.key) == [
            Scope("t1", "u1"),
            Scope("t1"),
        ] or {s.key for s in await store.scopes("t1")} == {"t1/u1", "t1/*"}
        assert await store.scopes("other") == []

    async def test_strict_mode_gives_the_same_answers(self, kit):
        store = kit(verify="full")
        v = await activate(store)
        await store.append(USER, [move(v, "deprecated", "dep")], actor=ACTOR)
        record = (await store.load(USER)).records["my_tool"]
        assert record.active is None
        assert (await store.verify_scope(USER)) == 4
