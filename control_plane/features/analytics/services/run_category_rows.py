"""``upsert_run_category_rows``: the old entry point of
``libs/database/run_category_repository.py``, one transaction per chunk.

Copied from that module's function. Each chunk runs in its own
``transaction()`` and commits on its own, as each old ``session.commit()``
did, so a long backfill is still resumable if it dies mid-run.
"""

from __future__ import annotations

from typing import Iterable

from control_plane.database.engine import transaction
from control_plane.features.analytics.repositories.run_categories import (
    RunCategoryRepository,
    map_csv_row,
)


def upsert_run_category_rows(
    rows: Iterable[dict],
    *,
    chunk_size: int = 500,
) -> dict:
    """Idempotently upsert categorizer CSV rows into ``public.run_categories``.

    Args:
        rows: categorizer CSV row dicts (see the repository's docstring).
        chunk_size: rows per INSERT statement; each chunk commits on its own so
            a long backfill is resumable if it dies mid-run.

    Returns:
        ``{"upserted": int, "skipped": int}`` — skipped = rows missing a
        business-key column.
    """
    values: list[dict] = []
    skipped = 0
    for row in rows:
        mapped = map_csv_row(row)
        if mapped is None:
            skipped += 1
            continue
        values.append(mapped)

    if not values:
        return {"upserted": 0, "skipped": skipped}

    upserted = 0
    for start in range(0, len(values), chunk_size):
        chunk = values[start : start + chunk_size]
        with transaction() as session:
            RunCategoryRepository(session).upsert_chunk(chunk)
        upserted += len(chunk)

    return {"upserted": upserted, "skipped": skipped}
