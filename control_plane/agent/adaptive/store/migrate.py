"""Move tool logs from one store to another (file to database, dev to prod).

Events are copied verbatim: their hashes cover time, tenant and user, so the
target's chain is byte-identical to the source's and keeps extending. Each scope
is verified before it is copied and the copy is refused when the target already
holds a different history of that scope (it may hold a prefix: a rerun resumes).

The command line is ``python -m control_plane.agent.adaptive.migrate_store``.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from control_plane.agent.adaptive.store.db import DbToolStore
from control_plane.agent.adaptive.store.file import FileToolStore


@dataclasses.dataclass
class MigrationReport:
    scopes: int = 0
    events_added: int = 0
    events_already_there: int = 0
    anchored: int = 0

    def line(self) -> str:
        return (
            f"{self.scopes} scopes, {self.events_added} events copied, "
            f"{self.events_already_there} already in the target, "
            f"{self.anchored} re-anchored"
        )


async def migrate(
    source: FileToolStore,
    target: DbToolStore,
    *,
    tenant: Optional[str] = None,
    dry_run: bool = False,
    reanchor_by: Optional[str] = None,
) -> MigrationReport:
    """Copy every scope of ``source`` (optionally one tenant's) into ``target``."""
    report = MigrationReport()
    for scope in source.scopes():
        if tenant is not None and scope.tenant_id != tenant:
            continue
        log = await source.read_log(scope)  # verifies the source chain
        before = len(await target.read_log(scope))
        report.scopes += 1
        if dry_run:
            report.events_added += max(len(log) - before, 0)
        else:
            report.events_added += await target.import_log(scope, log)
        report.events_already_there += min(before, len(log))
        if reanchor_by and await target.reanchor(scope, by=reanchor_by):
            report.anchored += 1
    return report


__all__ = ["MigrationReport", "migrate"]
