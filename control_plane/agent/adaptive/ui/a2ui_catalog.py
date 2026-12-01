"""The client's catalog as an A2UI v1.0 catalog definition (JSON Schema).

A2UI validates messages against a catalog: ``agent_to_renderer.json`` refers to
``catalog.json#/$defs/anyComponent``. The client already sends us its catalog
(``domain/declarative.Catalog``); this renders it in the spec's shape
(``catalog_definition.json``: ``components`` as a name-keyed map, each an object schema
with ``component: {const}``; ``$defs.anyComponent`` / ``anyFunction``), using only the
``common_types.json`` definitions a catalog may reference (``Dynamic*``,
``DataBinding``, ``ChildList``, ``ComponentId``, ``Action``).

Used by the tests to validate every message we emit, and available to a client that
wants the catalog we reason about. ``$id`` is left out: the consumer aliases the
document as ``catalog.json`` next to ``agent_to_renderer.json`` (what the official
test runner does).
"""

from __future__ import annotations

from typing import Any

from control_plane.agent.adaptive.domain.declarative import (
    DEFAULT_SLOT,
    Catalog,
    ComponentSpec,
    PropSpec,
)
from control_plane.agent.adaptive.ui.a2ui import A2UI_VERSION, RESERVED

_COMMON = "common_types.json#/$defs/"


def _ref(name: str) -> dict[str, Any]:
    return {"$ref": _COMMON + name}


def _literal_or_binding(literal: dict[str, Any]) -> dict[str, Any]:
    return {"oneOf": [literal, _ref("DataBinding")]}


def prop_schema(prop: PropSpec) -> dict[str, Any]:
    kind = prop.type
    plain = prop.enum == () and prop.max_length is None
    if kind == "string":
        if plain:
            return _ref("DynamicString")
        literal: dict[str, Any] = {"type": "string"}
        if prop.enum:
            literal["enum"] = list(prop.enum)
        if prop.max_length is not None:
            literal["maxLength"] = prop.max_length
        return _literal_or_binding(literal)
    if kind in ("number", "integer"):
        literal = {"type": kind}
        if prop.minimum is not None:
            literal["minimum"] = prop.minimum
        if prop.maximum is not None:
            literal["maximum"] = prop.maximum
        if prop.enum:
            literal["enum"] = list(prop.enum)
        return _literal_or_binding(literal)
    if kind == "boolean":
        return _ref("DynamicBoolean")
    if kind in ("array", "object"):
        return _literal_or_binding({"type": kind})
    return _ref("DynamicValue")


def component_schema(spec: ComponentSpec) -> dict[str, Any]:
    properties: dict[str, Any] = {"component": {"const": spec.name}}
    required = ["component"]
    for prop in spec.props:
        if prop.name in RESERVED:
            continue
        properties[prop.name] = prop_schema(prop)
        if prop.required:
            required.append(prop.name)
    for slot in spec.slots:
        properties[slot.name] = (
            _ref("ComponentId")
            if slot.max == 1 and slot.name != DEFAULT_SLOT
            else _ref("ChildList")
        )
    for event in spec.events:
        properties[event] = _ref("Action")
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    schema["required"] = required
    if spec.description:
        schema["description"] = spec.description
    return schema


def catalog_definition(catalog: Catalog) -> dict[str, Any]:
    """``catalog_definition.json``-shaped document for ``catalog``."""
    components = {spec.name: component_schema(spec) for spec in catalog.components}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "protocolVersion": A2UI_VERSION,
        "catalogId": catalog.id,
        "title": catalog.id,
        "components": components,
        "functions": {},
        "$defs": {
            "anyComponent": {
                "oneOf": [{"$ref": f"#/components/{name}"} for name in components],
                "discriminator": {"propertyName": "component"},
            },
            # no functions in this catalog: matches nothing
            "anyFunction": {"not": {}},
        },
    }


__all__ = ["catalog_definition", "component_schema", "prop_schema"]
