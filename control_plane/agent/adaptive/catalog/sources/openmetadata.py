"""Cards from an existing OpenMetadata catalog (PROTOTYPE: written against its published table schema,
not yet run against a live server).

A client that already runs OpenMetadata has the descriptions, declared keys, query-log popularity and
co-use joins this search wants. This adapter reads ``GET /api/v1/tables`` and maps each table entity to
an ``Entity``; nothing is copied into our own store. Pass the CALLER's own token to ``fetch``: the
catalog then only returns tables that person may see (permissions stay the catalog's). Sample rows are
never requested (they can hold patient data).

``fetch`` is injected (path, query params -> parsed JSON) so core pins no HTTP client or credentials.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from control_plane.agent.adaptive.catalog.domain import (
    KEY,
    Entity,
    Field,
    FieldStats,
    Relation,
    categorise,
)
from control_plane.agent.adaptive.catalog.ports import CatalogSource

Fetch = Callable[[str, Mapping[str, Any]], Awaitable[Mapping[str, Any]]]
_FIELDS = "columns,tableConstraints,usageSummary,joins,tags,domains"


def _table_of(fqn: str) -> str:
    """``service.db.schema.table.column`` -> ``table`` (a column fqn) ; a table fqn -> its last part."""
    parts = fqn.split(".")
    return parts[-2] if len(parts) >= 2 else fqn


def _tail(fqn: str) -> str:
    return fqn.split(".")[-1]


def entity_from(table: Mapping[str, Any], source: str) -> Entity:
    pk_cols = {
        c
        for tc in table.get("tableConstraints") or []
        if tc.get("constraintType") == "PRIMARY_KEY"
        for c in tc.get("columns") or []
    }
    fields = []
    for col in table.get("columns") or []:
        name = col["name"]
        dtype = col.get("dataTypeDisplay") or col.get("dataType") or ""
        cat = (
            KEY
            if name in pk_cols or col.get("constraint") == "PRIMARY_KEY"
            else categorise(dtype, FieldStats())
        )
        fields.append(Field(name, dtype, col.get("description") or "", cat))
    relations: list[Relation] = []
    for tc in table.get("tableConstraints") or []:
        if tc.get("constraintType") != "FOREIGN_KEY":
            continue
        for mine, theirs in zip(
            tc.get("columns") or [], tc.get("referredColumns") or []
        ):
            relations.append(Relation(mine, _table_of(theirs), _tail(theirs)))
    joins = table.get("joins") or {}
    seen = {(r.field, r.target) for r in relations}
    for cj in joins.get("columnJoins") or []:
        for other in cj.get("joinedWith") or []:
            target = _table_of(other["fullyQualifiedName"])
            if (cj["columnName"], target) not in seen and target != table["name"]:
                relations.append(
                    Relation(
                        cj["columnName"],
                        target,
                        _tail(other["fullyQualifiedName"]),
                        "logs",
                    )
                )
                seen.add((cj["columnName"], target))
    usage = float(
        ((table.get("usageSummary") or {}).get("monthlyStats") or {}).get("count") or 0
    )
    tags = [t.get("tagFQN", "") for t in table.get("tags") or [] if t.get("tagFQN")]
    tags += [
        d.get("displayName") or d.get("name", "") for d in table.get("domains") or []
    ]
    return Entity(
        source,
        table["name"],
        table.get("description") or "",
        fields,
        relations,
        usage=usage,
        tags=[t for t in tags if t],
        kind=str(table.get("tableType") or "table").lower(),
    )


class OpenMetadataSource(CatalogSource):
    def __init__(
        self, fetch: Fetch, *, name: str = "openmetadata", page: int = 100
    ) -> None:
        self.fetch, self.name, self.page = fetch, name, page

    async def entities(self, *, allowed: Optional[set[str]] = None) -> Sequence[Entity]:
        out: list[Entity] = []
        after: Optional[str] = None
        while True:
            params: dict[str, Any] = {"limit": self.page, "fields": _FIELDS}
            if after:
                params["after"] = after
            body = await self.fetch("/api/v1/tables", params)
            for table in body.get("data") or []:
                if allowed is None or table["name"] in allowed:
                    out.append(entity_from(table, self.name))
            after = (body.get("paging") or {}).get("after")
            if not after:
                return out


__all__ = ["Fetch", "OpenMetadataSource", "entity_from"]
