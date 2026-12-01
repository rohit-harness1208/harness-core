"""Store contract: every ``ToolStore`` must pass these (memory, file, db on SQLite
and, with ``HARNESS_TEST_PG_URL``, db on Postgres)."""

import dataclasses
import json

import pytest
from store_support import BACKENDS, StoreKit

from control_plane.agent.adaptive.domain.errors import (
    ConcurrencyConflict,
    IllegalTransition,
    IntegrityError,
)
from control_plane.agent.adaptive.domain.events import (
    Actor,
    Event,
    RunStarted,
    ToolVersionEvent,
)
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import (
    ToolTest,
    ToolVersion,
    VersionStatus,
)
from control_plane.agent.adaptive.store import FileToolStore
from control_plane.agent.adaptive.testing import FakeClock

ACTOR = Actor("adaptive", "run-1")
USER = Scope("t1", "u1")


def make_version(number=1, text="x"):
    return ToolVersion.build(
        name="my_tool",
        number=number,
        description="d",
        code=f"def run(args, ctx):\n    return {{'context': '{text}'}}\n",
        args_schema={"type": "object", "properties": {}},
        tests=[ToolTest.build("t", {}, {"contains": text})],
    )


def draft(version, eid):
    return Event(
        eid,
        ToolVersionEvent(
            "my_tool", version.number, version.hash, "draft", content=version.to_dict()
        ),
    )


def move(version, state, eid):
    return Event(eid, ToolVersionEvent("my_tool", version.number, version.hash, state))


@pytest.fixture(params=BACKENDS)
def make_store(request, tmp_path):
    kit = StoreKit(request.param, tmp_path)
    yield kit
    kit.dispose()


async def activate(store, scope=USER, number=1, text="x"):
    v = make_version(number, text)
    await store.append(
        scope,
        [
            draft(v, f"d{number}{scope.key}"),
            move(v, "tested", f"t{number}{scope.key}"),
            move(v, "active", f"a{number}{scope.key}"),
        ],
        actor=ACTOR,
    )
    return v


class TestContract:
    async def test_empty_scope(self, make_store):
        snapshot = await make_store().load(USER)
        assert dict(snapshot.records) == {} and snapshot.catalog_version == 0
        assert await make_store().read_log(USER) == []

    async def test_append_folds_into_the_catalog(self, make_store):
        store = make_store()
        v = await activate(store)
        snapshot = await store.load(USER)
        assert snapshot.records["my_tool"].active == v
        assert snapshot.catalog_version == 3

    async def test_envelope_is_stamped_from_host_context(self, make_store):
        store = make_store()
        await store.append(USER, [Event("e1", RunStarted())], actor=ACTOR)
        (env,) = await store.read_log(USER)
        assert (env.tenant, env.principal, env.run_id, env.seq) == (
            "t1",
            "u1",
            "run-1",
            1,
        )

    async def test_only_catalog_events_move_the_catalog_version(self, make_store):
        store = make_store()
        await store.append(USER, [Event("e1", RunStarted())], actor=ACTOR)
        assert (await store.load(USER)).catalog_version == 0

    async def test_append_is_idempotent_and_burns_no_sequence(self, make_store):
        store = make_store()
        first = await store.append(USER, [Event("same", RunStarted())], actor=ACTOR)
        again = await store.append(
            USER,
            [Event("same", RunStarted()), Event("next", RunStarted())],
            actor=ACTOR,
        )
        assert again[0] == first[0]
        assert [e.seq for e in await store.read_log(USER)] == [1, 2]

    async def test_read_log_after_seq(self, make_store):
        store = make_store()
        await store.append(
            USER, [Event(f"e{i}", RunStarted()) for i in range(4)], actor=ACTOR
        )
        assert [e.seq for e in await store.read_log(USER, after_seq=2)] == [3, 4]

    async def test_optimistic_catalog_lock(self, make_store):
        store = make_store()
        v = make_version()
        await store.append(
            USER, [draft(v, "d1")], actor=ACTOR, expected_catalog_version=0
        )
        with pytest.raises(ConcurrencyConflict) as error:
            await store.append(
                USER, [move(v, "tested", "t1")], actor=ACTOR, expected_catalog_version=0
            )
        assert error.value.details == {"expected": 0, "actual": 1}
        await store.append(
            USER, [move(v, "tested", "t1")], actor=ACTOR, expected_catalog_version=1
        )

    async def test_run_events_do_not_cause_conflicts(self, make_store):
        store = make_store()
        v = make_version()
        await store.append(USER, [draft(v, "d1")], actor=ACTOR)
        await store.append(USER, [Event("noise", RunStarted())], actor=ACTOR)
        await store.append(
            USER, [move(v, "tested", "t1")], actor=ACTOR, expected_catalog_version=1
        )

    async def test_illegal_transition_stores_nothing(self, make_store):
        store = make_store()
        v = make_version()
        await store.append(USER, [draft(v, "d1")], actor=ACTOR)
        with pytest.raises(IllegalTransition):
            await store.append(
                USER,
                [Event("noise", RunStarted()), move(v, "active", "a1")],
                actor=ACTOR,
            )
        assert len(await store.read_log(USER)) == 1

    async def test_scopes_are_isolated_by_tenant_and_user(self, make_store):
        store = make_store()
        await activate(store, USER)
        for other in (Scope("t1", "u2"), Scope("t2", "u1"), Scope("t1")):
            assert dict((await store.load(other)).records) == {}
        assert "my_tool" in (await store.load(USER)).records

    async def test_soft_delete_and_rollback_are_events(self, make_store):
        store = make_store()
        v1 = await activate(store)
        v2 = make_version(2, "y")
        await store.append(
            USER,
            [
                draft(v2, "d2"),
                move(v2, "tested", "t2"),
                move(v1, "deprecated", "dep1"),
                move(v2, "active", "a2"),
            ],
            actor=ACTOR,
        )
        await store.append(USER, [move(v2, "deleted", "del")], actor=ACTOR)
        record = (await store.load(USER)).records["my_tool"]
        assert record.active is None and record.state.value == "deleted"
        await store.append(USER, [move(v1, "active", "back")], actor=ACTOR)
        record = (await store.load(USER)).records["my_tool"]
        assert record.active == v1 and len(record.entries) == 2
        assert record.entries[1].status is VersionStatus.DELETED

    async def test_persistent_stores_survive_a_new_instance(self, make_store):
        store = make_store()
        await activate(store)
        reopened = make_store()
        records = (await reopened.load(USER)).records
        if make_store.persistent:
            assert records["my_tool"].active is not None
            assert len(await reopened.read_log(USER)) == 3
        else:
            assert dict(records) == {}


class TestFileIntegrity:
    def log_path(self, tmp_path):
        (path,) = list(tmp_path.glob("*/events.jsonl"))
        return path

    async def test_edited_line_is_refused(self, tmp_path):
        store = FileToolStore(tmp_path, FakeClock())
        await activate(store)
        path = self.log_path(tmp_path)
        lines = path.read_text().splitlines()
        data = json.loads(lines[0])
        data["body_json"] = data["body_json"].replace("my_tool", "other_tool")
        lines[0] = json.dumps(data)
        path.write_text("\n".join(lines) + "\n")
        with pytest.raises(IntegrityError):
            await store.load(USER)

    async def test_dropped_line_and_garbage_are_refused(self, tmp_path):
        store = FileToolStore(tmp_path, FakeClock())
        await activate(store)
        path = self.log_path(tmp_path)
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[1:]) + "\n")
        with pytest.raises(IntegrityError):
            await store.load(USER)
        path.write_text("not json\n")
        with pytest.raises(IntegrityError):
            await store.read_log(USER)

    async def test_edited_code_in_content_is_refused(self, tmp_path):
        store = FileToolStore(tmp_path, FakeClock())
        v = make_version()
        await store.append(USER, [draft(v, "d1")], actor=ACTOR)
        path = self.log_path(tmp_path)
        data = json.loads(path.read_text())
        body = json.loads(data["body_json"])
        body["content"]["code"] = "evil"
        data["body_json"] = json.dumps(body)
        path.write_text(json.dumps(data) + "\n")
        with pytest.raises(IntegrityError):
            await store.load(USER)

    async def test_directory_is_a_hash_not_the_id(self, tmp_path):
        store = FileToolStore(tmp_path, FakeClock())
        await activate(store)
        (directory,) = [p for p in tmp_path.iterdir()]
        assert "t1" not in directory.name and "u1" not in directory.name
        assert json.loads((directory / "scope.json").read_text()) == {
            "tenant": "t1",
            "user": "u1",
        }


def test_make_version_is_stable():
    assert dataclasses.is_dataclass(make_version())
