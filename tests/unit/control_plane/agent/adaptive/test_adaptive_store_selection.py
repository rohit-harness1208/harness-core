"""Choosing the tool store: ``adaptive.tool_store`` in the client's config, the kernel's
registry, the factories, the add-on's lazy store, and the file-to-db migration tool."""

import asyncio
import base64

import pytest
from pydantic import ValidationError
from store_support import StoreKit
from test_adaptive_store import ACTOR, USER, activate

from control_plane.agent.adaptive.domain.events import Event, RunStarted
from control_plane.agent.adaptive.migrate_store import main as migrate_main
from control_plane.agent.adaptive.store import (
    DbToolStore,
    FileToolStore,
    MemoryToolStore,
)
from control_plane.agent.adaptive.store.factory import (
    db_store,
    file_store,
    memory_store,
)
from control_plane.agent.adaptive.store.migrate import migrate
from control_plane.agent.adaptive.testing import FakeClock
from control_plane.agent.kernel import TOOL_STORES, AgentKernel
from control_plane.agent.runtime.adaptive_wiring import KernelToolStore
from control_plane.config import load_settings
from control_plane.tenancy.domain.client_config import AdaptiveConfig
from control_plane.tenancy.services.client_config import load_client_config


def config(**update):
    return load_client_config("clienta").model_copy(update=update)


DEV_KEYS = '{"k1": "%s"}' % base64.b64encode(b"k" * 32).decode()


def adaptive(store):
    """A deep_agent client with the adaptive add-on on, keeping its tools in ``store``."""
    return config(
        agent_runtime="deep_agent",
        adaptive=AdaptiveConfig(enabled=True, tool_store=store),
    )


class TestKernelPlugin:
    def test_memory_is_the_default_for_every_client(self):
        assert AdaptiveConfig().tool_store == "memory"
        kernel = AgentKernel.from_config(config())
        assert kernel.addons == ()  # off: no add-on, no store of its own
        assert isinstance(kernel.tool_store, MemoryToolStore)

    @pytest.mark.parametrize(
        "name,kind",
        [("memory", MemoryToolStore), ("file", FileToolStore), ("db", DbToolStore)],
    )
    def test_the_config_picks_the_store(self, name, kind, monkeypatch, tmp_path):
        monkeypatch.setenv("ADAPTIVE_TOOL_STORE_PATH", str(tmp_path))
        monkeypatch.setenv(
            "ADAPTIVE_INTEGRITY_KEYS", DEV_KEYS
        )  # the db store needs one
        monkeypatch.setattr(
            "control_plane.agent.adaptive.store.factory.get_settings", load_settings
        )
        kernel = AgentKernel.from_config(adaptive(name)).check()
        assert isinstance(kernel.tool_store, kind)
        assert kernel.tool_store is kernel.tool_store  # one per process

    def test_an_unknown_store_fails_at_load(self):
        with pytest.raises(ValidationError, match="tool_store"):
            AdaptiveConfig(enabled=True, tool_store="dynamodb")
        assert sorted(TOOL_STORES) == ["db", "file", "memory"]

    def test_the_config_rejects_a_blank_store_name(self):
        with pytest.raises(ValidationError):
            AdaptiveConfig(enabled=True, tool_store=" ")

    def test_the_db_factory_connects_to_nothing_until_used(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_INTEGRITY_KEYS", DEV_KEYS)
        monkeypatch.setattr(
            "control_plane.agent.adaptive.store.factory.get_settings", load_settings
        )
        store = db_store(FakeClock())
        assert isinstance(store, DbToolStore) and store.verify == "tail"
        assert isinstance(memory_store(FakeClock()), MemoryToolStore)

    def test_the_file_factory_reads_the_path_setting(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ADAPTIVE_TOOL_STORE_PATH", str(tmp_path / "tools"))
        monkeypatch.setattr(
            "control_plane.agent.adaptive.store.factory.get_settings", load_settings
        )
        assert file_store(FakeClock()).root == tmp_path / "tools"


class TestRuntimeStore:
    async def test_the_runtime_store_follows_the_kernel(self, monkeypatch):
        kernel = AgentKernel.from_config(adaptive("memory"))
        monkeypatch.setattr("control_plane.agent.kernel.current_kernel", lambda: kernel)
        store = KernelToolStore()
        await store.append(USER, [Event("e1", RunStarted())], actor=ACTOR)
        assert [e.seq for e in await store.read_log(USER)] == [1]
        assert (await store.load(USER)).catalog_version == 0
        assert store.inner is kernel.tool_store


class TestMigrationTool:
    async def seeded(self, tmp_path):
        source = FileToolStore(tmp_path / "source", FakeClock())
        await activate(source, USER)
        await source.append(USER, [Event("run", RunStarted())], actor=ACTOR)
        return source

    async def test_migrate_reports_and_is_resumable(self, tmp_path):
        source = await self.seeded(tmp_path)
        kit = StoreKit("db_sqlite", tmp_path)
        try:
            target = kit()
            dry = await migrate(source, target, dry_run=True)
            assert (dry.scopes, dry.events_added) == (1, 4)
            assert await target.read_log(USER) == []
            first = await migrate(source, target)
            assert (first.events_added, first.events_already_there) == (4, 0)
            again = await migrate(source, target)
            assert (again.events_added, again.events_already_there) == (0, 4)
            assert await target.read_log(USER) == await source.read_log(USER)
            assert (await migrate(source, target, tenant="other")).scopes == 0
        finally:
            kit.dispose()

    def test_the_command_line_copies_into_the_database(
        self, tmp_path, monkeypatch, capsys
    ):
        source = asyncio.run(self.seeded(tmp_path))
        kit = StoreKit("db_sqlite", tmp_path)
        try:
            monkeypatch.setattr(
                "control_plane.agent.adaptive.migrate_store.DbToolStore",
                lambda clock, keys=None: DbToolStore(
                    clock, transaction=kit.sessions.begin, keys=keys
                ),
            )
            assert migrate_main(["--from-file", str(source.root)]) == 0
            assert "1 scopes, 4 events copied" in capsys.readouterr().out
            assert len(asyncio.run(kit().read_log(USER))) == 4
            assert migrate_main(["--from-file", str(source.root), "--dry-run"]) == 0
            assert "dry run: 1 scopes, 0 events copied" in capsys.readouterr().out
        finally:
            kit.dispose()


def test_the_db_store_refuses_to_start_without_a_key(monkeypatch):
    monkeypatch.delenv("ADAPTIVE_INTEGRITY_KEYS", raising=False)
    monkeypatch.delenv("ADAPTIVE_INTEGRITY_WRAPPED_KEYS", raising=False)
    monkeypatch.setattr(
        "control_plane.agent.adaptive.store.factory.get_settings", load_settings
    )
    from control_plane.agent.adaptive.domain.errors import IntegrityError

    with pytest.raises(IntegrityError):
        db_store(FakeClock())
