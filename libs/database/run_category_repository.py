"""Write path for ``public.run_categories`` (Rep Dashboard Section 3).

Single, shared, idempotent upsert used by BOTH writers so there is one place
to change:

- ``daily_run_categorizer`` dual-writes each batch here right after the S3 CSV
  upload succeeds.
- ``scripts/backfill_run_categories.py`` streams historical S3 CSVs through the
  same path.

Both hand us the categorizer's CSV row shape (the dict produced by
``DailyRunCategorizer.convert_json_to_csv_data``): ``run_id``, ``session_id``,
``user_id``, ``category``, ``category_type``, ``created_at``, ``created_date``,
``primary_query``, ``run_type``, ``persona``, ``reasoning``, ``confidence``.
Live rows carry ``confidence`` as a float; backfilled rows (csv.DictReader)
carry everything as strings — the mapper tolerates both. ``persona`` is absent
in legacy CSVs (pre-ENG-646) → stored NULL.

Idempotency comes from ``UNIQUE(run_id, category, category_type)``: a re-run,
a backfill overlapping the daily job, or a retry all resolve to a no-op update.
``created_at`` (landing timestamp) is intentionally NOT touched on conflict so
the earliest landing time is preserved; ``updated_at`` is bumped.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert as pg_insert

from libs.database.sync_models import RunCategory
from libs.database.sync_session import SyncSessionLocal
from libs.logging.logging import get_logger

logger = get_logger(__name__)

# Columns that make up the business key — a row missing any of these cannot be
# keyed and is skipped (counted, not silently dropped).
_REQUIRED_KEYS = ("run_id", "category", "category_type")

_UPSERT_CONSTRAINT = "uq_run_categories_run_category_type"

# Matches DailyRunCategorizer.convert_timestamp_to_datetime output.
_CREATED_AT_FMT = "%Y-%m-%d %H:%M:%S"
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _clean(value: Any) -> Optional[str]:
    """Trim to a non-empty string, else None."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _to_confidence(value: Any) -> Optional[float]:
    """Parse the CSV ``confidence`` (float on the live path, str on backfill)."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_run_created_at(value: Any) -> datetime:
    """Parse the CSV ``created_at`` (``YYYY-MM-DD HH:MM:SS``) into an aware UTC
    datetime.

    The categorizer writes this string as naive local-clock time; we treat it
    as UTC. Absolute correctness matters less than internal consistency here:
    both the live dual-write and the backfill produce the string the same way,
    so windowing (this-week / WoW) compares like with like. Malformed / missing
    values fall back to the epoch (mirrors the categorizer's own fallback) so a
    single bad row never aborts a batch.
    """
    text = _clean(value)
    if not text:
        return _EPOCH_UTC
    try:
        return datetime.strptime(text, _CREATED_AT_FMT).replace(tzinfo=timezone.utc)
    except ValueError:
        # Tolerate ISO-ish variants (e.g. a stray 'T' or trailing offset).
        try:
            parsed = datetime.fromisoformat(text)
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            return _EPOCH_UTC


def map_csv_row(row: dict) -> Optional[dict]:
    """Map one categorizer CSV row dict to a ``run_categories`` value dict.

    Returns None if the row is missing a business-key column (caller counts it
    as skipped).
    """
    if any(not _clean(row.get(k)) for k in _REQUIRED_KEYS):
        return None
    return {
        "run_id": _clean(row.get("run_id")),
        "session_id": _clean(row.get("session_id")) or "",
        "user_id": _clean(row.get("user_id")) or "",
        "category": _clean(row.get("category")),
        "category_type": _clean(row.get("category_type")),
        "run_type": _clean(row.get("run_type")),
        # persona ('tam'|'msl'|'tll'); absent in legacy CSVs → NULL (excluded
        # from persona-scoped Section 3 reads).
        "persona": _clean(row.get("persona")),
        "confidence": _to_confidence(row.get("confidence")),
        "reasoning": _clean(row.get("reasoning")),
        "primary_query": _clean(row.get("primary_query")),
        "run_created_at": _parse_run_created_at(row.get("created_at")),
    }


def upsert_run_category_rows(
    rows: Iterable[dict],
    *,
    chunk_size: int = 500,
) -> dict:
    """Idempotently upsert categorizer CSV rows into ``public.run_categories``.

    Args:
        rows: categorizer CSV row dicts (see module docstring).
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
    with SyncSessionLocal() as session:
        for start in range(0, len(values), chunk_size):
            chunk = values[start : start + chunk_size]
            stmt = pg_insert(RunCategory).values(chunk)
            stmt = stmt.on_conflict_do_update(
                constraint=_UPSERT_CONSTRAINT,
                set_={
                    "session_id": stmt.excluded.session_id,
                    "user_id": stmt.excluded.user_id,
                    "run_type": stmt.excluded.run_type,
                    # Never downgrade a set persona back to NULL: a legacy
                    # (pre-ENG-646) S3 CSV carries no persona, so re-running the
                    # S3→PG backfill over old files must not wipe a persona set
                    # by the persona backfill. COALESCE(new, existing).
                    "persona": func.coalesce(
                        stmt.excluded.persona, RunCategory.persona
                    ),
                    "confidence": stmt.excluded.confidence,
                    "reasoning": stmt.excluded.reasoning,
                    "primary_query": stmt.excluded.primary_query,
                    "run_created_at": stmt.excluded.run_created_at,
                    # created_at (landing time) intentionally preserved.
                    "updated_at": func.now(),
                },
            )
            session.execute(stmt)
            session.commit()
            upserted += len(chunk)

    return {"upserted": upserted, "skipped": skipped}
