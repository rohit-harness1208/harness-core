"""A catalog entry: what a retrieval layer knows about one table, object or endpoint.

Pure (standard library only). Every structured source, whatever it is (SQL database, warehouse,
business-app objects, REST API, files), is described to the agent by the same small ``Entity``;
the search never touches the data. Judgements about meaning (a description, what a column is for)
come from the source's own docs or a model; facts about shape (is this column a key, an enum, a
date, a measure) are statistics, computed here.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Optional, Sequence

# What a field is, decided from its statistics (never from its name).
KEY, ENUM, DATE, MEASURE, TEXT = "key", "enum", "date", "measure", "text"
_NUMERIC = ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC", "BIGINT", "SMALLINT", "LONG")
_TEMPORAL = ("DATE", "TIME")


_STOP = frozenset(
    "the a an of to in is are my me i do how what which who for and on at by with from this that it be "
    "have has was our we can show list".split()
)


def lexical_form(text: str) -> str:
    """Words as the lexical index sees them: lowercase, identifiers split on ``_``, common function
    words dropped, a plural ``s`` folded. Applied to the cards and to the query alike (English)."""
    words = []
    for w in "".join(c if c.isalnum() else " " for c in text.lower()).split():
        if w in _STOP:
            continue
        words.append(w[:-1] if len(w) > 3 and w.endswith("s") else w)
    return " ".join(words)


@dataclasses.dataclass(frozen=True)
class FieldStats:
    """Facts a source can cheaply measure about one field (any may be unknown)."""

    rows: Optional[int] = None
    distinct: Optional[int] = None
    nulls: Optional[int] = None
    values: Sequence[
        str
    ] = ()  # a few example values (only if the field may show values)


def categorise(type_name: str, stats: FieldStats) -> str:
    """key / enum / date / measure / text, from type and statistics alone."""
    t = (type_name or "").upper()
    if any(x in t for x in _TEMPORAL):
        return DATE
    rows, distinct = stats.rows, stats.distinct
    if rows and distinct is not None:
        if rows > 1 and distinct >= 0.95 * rows:
            return KEY
        if distinct <= 12 and distinct <= 0.5 * rows:
            return ENUM
    numeric = any(x in t for x in _NUMERIC)
    if numeric:
        return MEASURE
    return TEXT


@dataclasses.dataclass(frozen=True)
class Field:
    name: str
    type: str = ""
    meaning: str = ""
    category: str = TEXT
    values: Sequence[str] = ()  # shown only for enums
    range: str = ""  # "from .. to .." of a date field: what time the data covers


@dataclasses.dataclass(frozen=True)
class Relation:
    """``field`` of this entity refers to ``target``.``target_field`` (declared or verified)."""

    field: str
    target: str
    target_field: str = ""
    how: str = "declared"  # declared | inferred


@dataclasses.dataclass(frozen=True)
class Entity:
    """One table / object / endpoint."""

    source: str  # which connected source it lives in (also the first domain filter)
    name: str
    description: str = ""
    fields: Sequence[Field] = ()
    relations: Sequence[Relation] = ()
    usage: float = 0.0  # popularity from the source's query log, if it has one
    tags: Sequence[str] = ()
    rows: Optional[int] = None
    kind: str = "table"
    purpose: str = ""  # what a row means (model-written, see describe.py)
    questions: Sequence[str] = ()  # example questions it answers (model-written)

    @property
    def id(self) -> str:
        return f"{self.source}.{self.name}"

    def text(self) -> str:
        """What is ranked: name, description, fields with meanings, enum values, tags."""
        parts = [
            f"{self.name.replace('_', ' ')} ({self.name}). {self.description}".strip()
        ]
        fields = []
        for f in self.fields:
            bit = f.name + (
                f" ({f.meaning})" if f.meaning and f.meaning != "key" else ""
            )
            if f.values:
                bit += ": " + ", ".join(f.values)
            fields.append(bit)
        if fields:
            parts.append("Fields: " + "; ".join(fields))
        if self.tags:
            parts.append("Tags: " + ", ".join(self.tags))
        if self.purpose:
            parts.append("Purpose: " + self.purpose)
        if self.questions:
            parts.append("Example questions: " + " | ".join(self.questions))
        return "\n".join(parts)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text().encode()).hexdigest()[:16]


def render(entity: Entity, *, max_fields: int = 14) -> str:
    """The compact card the agent reads (an M-Schema style line per field)."""
    head = f"{entity.id} [{entity.kind}]" + (
        f" - {entity.description}" if entity.description else ""
    )
    lines = [head]
    for f in list(entity.fields)[:max_fields]:
        extra = []
        if f.category in (KEY, ENUM, DATE, MEASURE):
            extra.append(f.category)
        if f.meaning and f.meaning != "key":
            extra.append(f.meaning)
        if f.values:
            extra.append("e.g. " + ", ".join(f.values))
        if f.range:
            extra.append("covers " + f.range)
        lines.append(
            f"  {f.name} {f.type}".rstrip()
            + (f" ({'; '.join(extra)})" if extra else "")
        )
    if len(entity.fields) > max_fields:
        lines.append(f"  ... {len(entity.fields) - max_fields} more fields")
    rels = [
        f"{r.field} -> {r.target}" + (f".{r.target_field}" if r.target_field else "")
        for r in entity.relations
    ]
    if rels:
        lines.append("  joins: " + ", ".join(rels))
    return "\n".join(lines)


def fingerprint(entities: Sequence[Entity]) -> str:
    """Changes when any entity's ranked text or relations change (so an index knows to rebuild)."""
    payload = json.dumps(
        sorted(
            (e.id, e.content_hash, [(r.field, r.target) for r in e.relations])
            for e in entities
        )
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


__all__ = [
    "DATE",
    "ENUM",
    "KEY",
    "MEASURE",
    "TEXT",
    "Entity",
    "Field",
    "FieldStats",
    "Relation",
    "categorise",
    "fingerprint",
    "render",
]
