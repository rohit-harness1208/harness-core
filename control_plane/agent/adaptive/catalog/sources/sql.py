"""Any SQL database, through a schema reader (SQLite, Postgres, MySQL, SQL Server, warehouses).

Reads tables, columns, comments and declared keys, and measures each column's statistics on a bounded
sample, so a column's category (key / enum / date / measure / text) comes from the data, not from its
name. Keys the database does not declare are inferred by inclusion: a column refers to another table's
key column when they share a name AND every sampled value is in that key. Example values are read for
enum columns only, and never for ``redact``-ed columns. Read-only.

The reader (``control_plane.database.schema_reader.SqlSchemaReader``) holds the SQLAlchemy; this
class turns what it returns into ``Entity`` cards.
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
from typing import Any, Callable, Mapping, Optional, Sequence

from control_plane.agent.adaptive.catalog.domain import (
    DATE,
    ENUM,
    KEY,
    MEASURE,
    Entity,
    Field,
    FieldStats,
    Relation,
    categorise,
)
from control_plane.agent.adaptive.catalog.ports import CatalogSource

#: an ISO date or timestamp, the way databases without a date type (SQLite, CSV loads) keep dates
_ISO_DATE = re.compile(r"^\d{4}-\d{2}(-\d{2})?([ T]\d{2}:\d{2}.*)?$")


def _dateish(reader: Any, table: str, column: str, type_name: str) -> bool:
    """A text column whose values are all ISO dates (judged on a few distinct values, from the data
    and not the column's name). A declared date type is already a date."""
    t = (type_name or "").upper()
    if t and not any(
        x in t for x in ("CHAR", "TEXT", "STRING", "CLOB", "DATE", "TIME")
    ):
        return False  # numbers and the like are not dates here
    sample = reader.values(table, column, 5)
    return bool(sample) and all(_ISO_DATE.match(v) for v in sample)


#: table -> (description, {column: meaning}) for databases that carry no comments of their own
Docs = Mapping[str, tuple[str, Mapping[str, str]]]


class SqlSource(CatalogSource):
    def __init__(
        self,
        reader: Any,
        *,
        name: str = "db",
        docs: Optional[Docs] = None,
        redact: Sequence[str] = (),
        infer_relations: bool = True,
    ) -> None:
        self.reader, self.name = reader, name
        self.docs = dict(docs or {})
        self.redact = {r.lower() for r in redact}  # "column" or "table.column"
        self.infer_relations = infer_relations

    @classmethod
    def sqlite(
        cls, connect: Callable[[], sqlite3.Connection], **kw: Any
    ) -> "SqlSource":
        """A SQLite database given as a connection factory (keyword args as for the constructor)."""
        from control_plane.database.schema_reader import SqlSchemaReader

        return cls(SqlSchemaReader.from_sqlite(connect), **kw)

    async def entities(self, *, allowed: Optional[set[str]] = None) -> Sequence[Entity]:
        return await asyncio.to_thread(self._read, allowed)

    # ---- sync internals (run in a worker thread) ------------------------------------------
    def _redacted(self, table: str, column: str) -> bool:
        return (
            column.lower() in self.redact or f"{table}.{column}".lower() in self.redact
        )

    def _read(self, allowed: Optional[set[str]]) -> list[Entity]:
        r = self.reader
        meta: dict[str, dict[str, Any]] = {}
        for table in (t for t in r.tables() if allowed is None or t in allowed):
            cols = r.columns(table)
            rows, counts = r.stats(table, [c[0] for c in cols])
            about, meanings = self.docs.get(table, ("", {}))
            fields = []
            for cname, ctype, comment in cols:
                distinct, nonnull = counts[cname]
                category = categorise(
                    ctype,
                    FieldStats(rows=rows, distinct=distinct, nulls=rows - nonnull),
                )
                redacted = self._redacted(table, cname)
                if (
                    category != MEASURE
                    and not redacted
                    and _dateish(r, table, cname, ctype)
                ):
                    category = DATE  # a text column that holds dates is a date column
                values = (
                    tuple(r.values(table, cname))
                    if category == ENUM and not redacted
                    else ()
                )
                span = ""
                if category == DATE and not redacted:
                    low_high = r.range(table, cname)
                    span = f"{low_high[0]} to {low_high[1]}" if low_high else ""
                fields.append(
                    Field(
                        cname,
                        ctype,
                        comment or meanings.get(cname, ""),
                        category,
                        values,
                        span,
                    )
                )
            declared = [Relation(c, t, tc) for c, t, tc in r.foreign_keys(table)]
            meta[table] = dict(
                fields=fields,
                rows=rows,
                about=r.table_comment(table) or about,
                rels=declared,
            )
        if self.infer_relations:
            keys: dict[str, list[str]] = {}
            for t, m in meta.items():
                for f in m["fields"]:
                    if f.category == KEY:
                        keys.setdefault(f.name, []).append(t)
            for a, m in meta.items():
                have = {(rel.field, rel.target) for rel in m["rels"]}
                for f in m["fields"]:
                    if f.category == KEY:
                        continue
                    for b in keys.get(f.name, []):
                        if (
                            b != a
                            and (f.name, b) not in have
                            and r.contained(a, f.name, b, f.name)
                        ):
                            m["rels"].append(Relation(f.name, b, f.name, "inferred"))
        return [
            Entity(self.name, t, m["about"], m["fields"], m["rels"], rows=m["rows"])
            for t, m in meta.items()
        ]


__all__ = ["Docs", "SqlSource"]
