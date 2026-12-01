"""Backends for the ToolStore contract: memory, file, database on SQLite and (when
``HARNESS_TEST_PG_URL`` names a Postgres, e.g. a container labelled ``harness=1``)
database on Postgres. One ``StoreKit`` builds stores over one backing, so a
second instance sees what the first stored (except memory, which is per object).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

from control_plane.agent.adaptive.store import (
    DbToolStore,
    FileToolStore,
    MemoryToolStore,
)
from control_plane.agent.adaptive.testing import FakeClock
from control_plane.database.base import Base
from control_plane.database.models.agent import (
    AdaptiveToolEvent,
    AdaptiveToolHead,
    AdaptiveToolRecord,
)

TABLES = [
    AdaptiveToolEvent.__table__,
    AdaptiveToolHead.__table__,
    AdaptiveToolRecord.__table__,
]
BACKENDS = ["memory", "file", "db_sqlite", "db_pg"]
PG_URL = os.environ.get("HARNESS_TEST_PG_URL")


def sqlite_engine(path: Path):
    """A file SQLite whose transactions start ``BEGIN IMMEDIATE`` (writers are
    serialised, as Postgres does with the head row lock; also makes SAVEPOINT
    behave: the documented pysqlite workaround)."""
    engine = create_engine(
        f"sqlite:///{path}", connect_args={"timeout": 60, "check_same_thread": False}
    )

    @event.listens_for(engine, "connect")
    def _connect(dbapi, _record):
        dbapi.isolation_level = None

    @event.listens_for(engine, "begin")
    def _begin(conn):
        conn.exec_driver_sql("BEGIN IMMEDIATE")

    return engine


class StoreKit:
    """Builds stores of one backend over one backing."""

    def __init__(self, kind: str, tmp_path: Path) -> None:
        self.kind = kind
        self.tmp_path = tmp_path
        self.engine = None
        if kind == "db_sqlite":
            self.engine = sqlite_engine(tmp_path / "adaptive.db")
        elif kind == "db_pg":
            if not PG_URL:
                pytest.skip("HARNESS_TEST_PG_URL is not set")
            self.engine = create_engine(PG_URL, pool_size=20, max_overflow=20)
        if self.engine is not None:
            Base.metadata.create_all(self.engine, tables=TABLES)
            if kind == "db_pg":
                with self.engine.begin() as conn:
                    for table in TABLES:
                        conn.execute(text(f"TRUNCATE {table.name}"))
            self.sessions = sessionmaker(self.engine, autoflush=False)

    @property
    def persistent(self) -> bool:
        return self.kind != "memory"

    @property
    def is_db(self) -> bool:
        return self.engine is not None

    def build(self, clock=None, **options):
        clock = clock or FakeClock()
        if self.kind == "memory":
            return MemoryToolStore(clock, options.get("keys"))
        if self.kind == "file":
            return FileToolStore(self.tmp_path / "files", clock, options.get("keys"))
        return DbToolStore(clock, transaction=self.sessions.begin, **options)

    __call__ = build

    def dispose(self) -> None:
        if self.engine is not None:
            self.engine.dispose()


def kit_fixture(tmp_path, kind):
    kit = StoreKit(kind, tmp_path)
    yield kit
    kit.dispose()
