"""A REST API described by its OpenAPI 3 document: one entity per operation (PROTOTYPE, tested on a
fixture document, not yet on a live API).

An operation becomes an ``endpoint`` entity: its summary and description, its parameters as fields
(an enum parameter lists its values, a date format makes a date field), and the properties of the
resource it returns. Operations that return or accept the same schema component are related (same
resource), so a question about orders also surfaces the endpoint that creates them. Read-only: it
reads the document, never calls the API. ``load`` is injected (returns the parsed document) so core
pins no HTTP client or credentials.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from control_plane.agent.adaptive.catalog.domain import (
    DATE,
    ENUM,
    MEASURE,
    TEXT,
    Entity,
    Field,
    Relation,
)
from control_plane.agent.adaptive.catalog.ports import CatalogSource

Load = Callable[[], Awaitable[Mapping[str, Any]]]
_METHODS = ("get", "post", "put", "patch", "delete")


def _resolve(doc: Mapping[str, Any], node: Any) -> tuple[Mapping[str, Any], str]:
    """``(schema, component name)`` following one level of ``$ref``."""
    if isinstance(node, Mapping) and "$ref" in node:
        name = str(node["$ref"]).rsplit("/", 1)[-1]
        target = doc.get("components", {}).get("schemas", {}).get(name, {})
        return target, name
    return (node if isinstance(node, Mapping) else {}), ""


def _field(name: str, schema: Mapping[str, Any], meaning: str = "") -> Field:
    values = tuple(str(v) for v in (schema.get("enum") or ())[:12])
    if values:
        category = ENUM
    elif str(schema.get("format", "")).startswith("date"):
        category = DATE
    elif schema.get("type") in ("integer", "number"):
        category = MEASURE
    else:
        category = TEXT
    return Field(
        name,
        str(schema.get("type", "")),
        meaning or str(schema.get("description", "")),
        category,
        values,
    )


def _body_schema(
    doc: Mapping[str, Any], content: Mapping[str, Any]
) -> tuple[Mapping[str, Any], str]:
    for media in (content or {}).values():
        return _resolve(doc, (media or {}).get("schema"))
    return {}, ""


def entities_from(doc: Mapping[str, Any], source: str) -> list[Entity]:
    rows: list[tuple[str, Entity, set[str]]] = []
    for path, item in (doc.get("paths") or {}).items():
        shared = [
            _field(p["name"], p.get("schema") or {}, p.get("description", ""))
            for p in item.get("parameters", [])
        ]
        for method in _METHODS:
            op = item.get(method)
            if not op:
                continue
            name = (
                op.get("operationId")
                or f"{method}_{path.strip('/').replace('/', '_').replace('{', '').replace('}', '')}"
            )
            fields = shared + [
                _field(p["name"], p.get("schema") or {}, p.get("description", ""))
                for p in op.get("parameters", [])
            ]
            schemas: set[str] = set()
            body, body_name = _body_schema(
                doc, (op.get("requestBody") or {}).get("content", {})
            )
            if body_name:
                schemas.add(body_name)
            for prop, sub in (body.get("properties") or {}).items():
                fields.append(_field(prop, _resolve(doc, sub)[0]))
            ok = next(
                (
                    r
                    for code, r in (op.get("responses") or {}).items()
                    if str(code).startswith("2")
                ),
                {},
            )
            out, out_name = _body_schema(doc, ok.get("content", {}))
            if out.get("type") == "array":
                out, out_name = _resolve(doc, out.get("items"))
            if out_name:
                schemas.add(out_name)
            for prop, sub in (out.get("properties") or {}).items():
                fields.append(_field(f"returns.{prop}", _resolve(doc, sub)[0]))
            text = " - ".join(
                x for x in (op.get("summary"), op.get("description")) if x
            )
            tags = tuple(op.get("tags") or ())
            rows.append(
                (
                    name,
                    Entity(
                        source,
                        name,
                        f"{method.upper()} {path}: {text}",
                        fields,
                        tags=tags,
                        kind="endpoint",
                    ),
                    schemas,
                )
            )
    out_entities = []
    for name, entity, schemas in rows:
        relations = [
            Relation(shared_name, other, how="declared")
            for shared_name in sorted(schemas)
            for other, _, other_schemas in rows
            if other != name and shared_name in other_schemas
        ][:4]
        out_entities.append(Entity(**{**entity.__dict__, "relations": relations}))
    return out_entities


class OpenApiSource(CatalogSource):
    def __init__(self, load: Load, *, name: str = "api") -> None:
        self.load, self.name = load, name

    async def entities(self, *, allowed: Optional[set[str]] = None) -> Sequence[Entity]:
        found = entities_from(await self.load(), self.name)
        return [e for e in found if allowed is None or e.name in allowed]


__all__ = ["Load", "OpenApiSource", "entities_from"]
