"""Backends of the durable trust state for the contract and race tests: memory,
database on SQLite and (with ``HARNESS_TEST_PG_URL``) database on Postgres.

``TrustKit.build()`` returns approvals, ledger and the clock expiry reads over
one backing, so a second ``build()`` is "the process after a restart" (memory
excepted: it loses everything, which is the point of the comparison).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from store_support import PG_URL, sqlite_engine

from control_plane.agent.adaptive.store import DbToolStore
from control_plane.agent.adaptive.testing import FakeClock
from control_plane.agent.adaptive.trust.approvals import InMemoryToolApprovalStore
from control_plane.agent.adaptive.trust.db import (
    DbOutcomeLedger,
    DbToolApprovalStore,
    DurableExpiryClock,
)
from control_plane.agent.adaptive.trust.writes import InMemoryOutcomeLedger
from control_plane.database.base import Base
from control_plane.database.models.agent import (
    AdaptiveApproval,
    AdaptiveApprovalEvent,
    AdaptiveToolEvent,
    AdaptiveToolHead,
    AdaptiveToolRecord,
    AdaptiveWriteCall,
    AdaptiveWriteEvent,
)

TRUST_TABLES = [
    AdaptiveApprovalEvent.__table__,
    AdaptiveApproval.__table__,
    AdaptiveWriteEvent.__table__,
    AdaptiveWriteCall.__table__,
]
STORE_TABLES = [
    AdaptiveToolEvent.__table__,
    AdaptiveToolHead.__table__,
    AdaptiveToolRecord.__table__,
]
BACKENDS = ["memory", "db_sqlite", "db_pg"]


@dataclasses.dataclass
class State:
    approvals: Any
    ledger: Any
    clock: Any  # what ApprovalService reads for expiry
    wall: FakeClock
    tools: Any = None  # a ToolStore over the same backing (db kinds)


class TrustKit:
    def __init__(self, kind: str, tmp_path: Path) -> None:
        self.kind = kind
        self.engine = None
        self._memory: tuple | None = None
        if kind == "db_sqlite":
            self.engine = sqlite_engine(tmp_path / "trust.db")
        elif kind == "db_pg":
            if not PG_URL:
                pytest.skip("HARNESS_TEST_PG_URL is not set")
            self.engine = create_engine(PG_URL, pool_size=30, max_overflow=30)
        if self.engine is not None:
            tables = [*STORE_TABLES, *TRUST_TABLES]
            Base.metadata.create_all(self.engine, tables=tables)
            if kind == "db_pg":
                with self.engine.begin() as conn:
                    for table in tables:
                        conn.execute(text(f"TRUNCATE {table.name}"))
            self.sessions = sessionmaker(self.engine, autoflush=False)

    @property
    def persistent(self) -> bool:
        return self.engine is not None

    def build(self, wall: FakeClock | None = None) -> State:
        wall = wall or FakeClock()
        if self.engine is None:
            if self._memory is None:
                self._memory = (InMemoryToolApprovalStore(), InMemoryOutcomeLedger())
            return State(*self._memory, wall, wall)
        stores: list = []
        expiry = DurableExpiryClock(
            wall, lambda: max(s.high_water_ms() for s in stores)
        )
        approvals = DbToolApprovalStore(expiry, transaction=self.sessions.begin)
        ledger = DbOutcomeLedger(expiry, transaction=self.sessions.begin)
        stores += [approvals, ledger]
        return State(
            approvals,
            ledger,
            expiry,
            wall,
            DbToolStore(wall, transaction=self.sessions.begin),
        )

    def restart(self, wall: FakeClock | None = None) -> State:
        """A new process over the same backing."""
        if self.engine is None:
            self._memory = None
        return self.build(wall)

    def dispose(self) -> None:
        if self.engine is not None:
            self.engine.dispose()
