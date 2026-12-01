"""Move a file tool store into the database.

    cd src && uv run python -m control_plane.agent.adaptive.migrate_store \\
        --from-file .adaptive_tools [--tenant TENANT] [--dry-run] \\
        [--legacy-source] [--reanchor --by OPERATOR]

With integrity keys configured (ADAPTIVE_INTEGRITY_*), a log written before the
keys existed is unsealed: ``--legacy-source`` reads an unkeyed file store and
``--reanchor`` then appends the keyed ``integrity_anchor`` event that vouches
for each copied scope. Re-anchoring trusts the log as it stands: run it in a
controlled window, after checking nobody else could write the store.

Writes into the database named by the ``DATABASE_*`` settings (run the
``adaptive_tool_store_001`` migration first). Safe to rerun: events already in
the target are skipped, a different history of a scope is refused.
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Optional, Sequence

from control_plane.agent.adaptive.store.db import DbToolStore
from control_plane.agent.adaptive.store.factory import integrity_keys
from control_plane.agent.adaptive.store.file import FileToolStore
from control_plane.agent.adaptive.store.migrate import migrate
from control_plane.agent.adaptive.system import SystemClock


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--from-file", required=True, help="the file store's root")
    parser.add_argument("--tenant", help="only this tenant's scopes")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--legacy-source", action="store_true")
    parser.add_argument("--reanchor", action="store_true")
    parser.add_argument("--by", default="", help="operator id recorded in the anchor")
    args = parser.parse_args(argv)
    if args.reanchor and not args.by:
        parser.error("--reanchor needs --by OPERATOR")
    clock = SystemClock()
    keys = integrity_keys()
    target = DbToolStore(clock, keys=keys)
    source = FileToolStore(args.from_file, clock, None if args.legacy_source else keys)
    report = asyncio.run(
        migrate(
            source,
            target,
            tenant=args.tenant,
            dry_run=args.dry_run,
            reanchor_by=args.by if args.reanchor and not args.dry_run else None,
        )
    )
    print(("dry run: " if args.dry_run else "") + report.line())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["main"]
