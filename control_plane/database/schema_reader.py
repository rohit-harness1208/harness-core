"""Reads the shape and statistics of a SQL database through SQLAlchemy, as plain Python values.

The catalog's SQL source (``agent/adaptive/catalog/sources/sql.py``) builds its entity cards from
this; it holds no SQLAlchemy itself (only ``database/`` may import it). Read-only: SELECTs and the
system catalog, nothing else. Every method is blocking; callers run it in a worker thread.
"""

from __future__ import annotations

import sqlite3
from typing import Callable, Optional

from sqlalchemy import Engine, create_engine, inspect, text


class SqlSchemaReader:
    def __init__(
        self,
        engine: Engine,
        *,
        schema: Optional[str] = None,
        sample_rows: int = 10_000,
    ) -> None:
        self.engine, self.schema, self.sample_rows = engine, schema, sample_rows
        self._inspector = None

    @classmethod
    def from_sqlite(
        cls, connect: Callable[[], sqlite3.Connection], **kw
    ) -> "SqlSchemaReader":
        """Over a SQLite connection factory (the process's own database, a file, an in-memory one)."""
        return cls(create_engine("sqlite://", creator=connect), **kw)

    @property
    def insp(self):
        if self._inspector is None:
            self._inspector = inspect(self.engine)
        return self._inspector

    def _q(self, ident: str) -> str:
        return self.engine.dialect.identifier_preparer.quote(ident)

    def tables(self) -> list[str]:
        return list(self.insp.get_table_names(schema=self.schema))

    def columns(self, table: str) -> list[tuple[str, str, str]]:
        """``(name, type, comment)`` per column."""
        return [
            (c["name"], str(c["type"]), c.get("comment") or "")
            for c in self.insp.get_columns(table, schema=self.schema)
        ]

    def table_comment(self, table: str) -> str:
        try:
            return (self.insp.get_table_comment(table, schema=self.schema) or {}).get(
                "text"
            ) or ""
        except NotImplementedError:  # this database has no table comments
            return ""

    def foreign_keys(self, table: str) -> list[tuple[str, str, str]]:
        """``(column, referred table, referred column)`` for each declared single-column key."""
        return [
            (
                fk["constrained_columns"][0],
                fk["referred_table"],
                (fk.get("referred_columns") or [""])[0],
            )
            for fk in self.insp.get_foreign_keys(table, schema=self.schema)
            if fk.get("constrained_columns")
        ]

    def stats(
        self, table: str, columns: list[str]
    ) -> tuple[int, dict[str, tuple[int, int]]]:
        """``(rows, {column: (distinct, non-null)})`` over the first ``sample_rows`` rows."""
        if not columns:
            return 0, {}
        exprs = ", ".join(
            f"COUNT(DISTINCT {self._q(c)}), COUNT({self._q(c)})" for c in columns
        )
        sql = f"SELECT COUNT(*), {exprs} FROM (SELECT * FROM {self._q(table)} LIMIT {self.sample_rows}) s"
        with self.engine.connect() as conn:
            row = conn.execute(text(sql)).fetchone()
        return int(row[0]), {
            c: (int(row[1 + 2 * n]), int(row[2 + 2 * n])) for n, c in enumerate(columns)
        }

    def values(self, table: str, column: str, limit: int = 12) -> list[str]:
        q = self._q(column)
        sql = f"SELECT DISTINCT {q} FROM {self._q(table)} WHERE {q} IS NOT NULL LIMIT {limit + 1}"
        with self.engine.connect() as conn:
            return [str(r[0]) for r in conn.execute(text(sql)).fetchall()][:limit]

    def range(self, table: str, column: str) -> Optional[tuple[str, str]]:
        """``(smallest, largest)`` value of a column, or None when it has none."""
        q = self._q(column)
        sql = f"SELECT MIN({q}), MAX({q}) FROM {self._q(table)} WHERE {q} IS NOT NULL"
        with self.engine.connect() as conn:
            low, high = conn.execute(text(sql)).fetchone()
        return None if low is None else (str(low), str(high))

    def contained(self, table: str, column: str, other: str, other_column: str) -> bool:
        """Every sampled distinct value of ``table.column`` is a value of ``other.other_column``
        (and there is at least one)."""
        sample = (
            f"SELECT DISTINCT {self._q(column)} v FROM {self._q(table)} "
            f"WHERE {self._q(column)} IS NOT NULL LIMIT 1000"
        )
        with self.engine.connect() as conn:
            total = (
                conn.execute(text(f"SELECT COUNT(*) FROM ({sample}) s")).scalar() or 0
            )
            if not total:
                return False
            hit = (
                conn.execute(
                    text(
                        f"SELECT COUNT(*) FROM ({sample}) s "
                        f"WHERE v IN (SELECT {self._q(other_column)} FROM {self._q(other)})"
                    )
                ).scalar()
                or 0
            )
        return hit == total


__all__ = ["SqlSchemaReader"]
