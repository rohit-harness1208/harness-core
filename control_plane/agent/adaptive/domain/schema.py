"""A small, strict JSON-schema subset for tool arguments, in pure Python.

The model writes ``args_schema``; the harness checks the schema itself once
(``validate_schema``) and every call's arguments against it
(``validate_instance``) before any code runs. Only the keywords below are
allowed, so a schema means the same thing to every engine and the validator
needs no third-party library. Unknown properties are rejected by default.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

TYPES = ("string", "integer", "number", "boolean", "array", "object")
KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "items",
        "enum",
        "description",
        "title",
        "default",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "additionalProperties",
    }
)
MAX_DEPTH = 4
MAX_PROPERTIES = 20


def canonical_json(value: Any) -> str:
    """Stable JSON text of ``value`` (sorted keys, no spaces); raises
    ``TypeError``/``ValueError`` for what JSON cannot hold."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def validate_schema(
    schema: Any, *, depth: int = 0, path: str = "args_schema"
) -> list[str]:
    """Problems with ``schema`` (empty when it is a valid object schema)."""
    problems: list[str] = []
    if not isinstance(schema, dict):
        return [f"{path} must be a JSON object"]
    if depth > MAX_DEPTH:
        return [f"{path} is nested deeper than {MAX_DEPTH} levels"]
    extra = sorted(set(schema) - KEYWORDS)
    if extra:
        problems.append(
            f"{path} uses unsupported keywords {extra} (allowed: {sorted(KEYWORDS)})"
        )
    kind = schema.get("type")
    if kind not in TYPES:
        problems.append(f"{path}.type must be one of {list(TYPES)}")
        return problems
    if depth == 0 and kind != "object":
        problems.append(f"{path}.type must be 'object' at the top level")
    if kind == "object":
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            problems.append(f"{path}.properties must be an object")
            properties = {}
        if len(properties) > MAX_PROPERTIES:
            problems.append(f"{path} has more than {MAX_PROPERTIES} properties")
        for name, child in properties.items():
            problems += validate_schema(
                child, depth=depth + 1, path=f"{path}.properties.{name}"
            )
        required = schema.get("required", [])
        if not isinstance(required, list) or not all(
            isinstance(item, str) for item in required
        ):
            problems.append(f"{path}.required must be a list of property names")
        else:
            missing = [item for item in required if item not in properties]
            if missing:
                problems.append(
                    f"{path}.required names undeclared properties {missing}"
                )
        if not isinstance(schema.get("additionalProperties", False), bool):
            problems.append(f"{path}.additionalProperties must be true or false")
    if kind == "array" and "items" in schema:
        problems += validate_schema(
            schema["items"], depth=depth + 1, path=f"{path}.items"
        )
    if "enum" in schema and (
        not isinstance(schema["enum"], list) or not schema["enum"]
    ):
        problems.append(f"{path}.enum must be a non-empty list")
    for keyword in ("enum", "default"):
        if keyword in schema and not _bounded_json(schema[keyword]):
            problems.append(
                f"{path}.{keyword} must be plain JSON (finite numbers, nested at "
                f"most {MAX_VALUE_DEPTH} levels)"
            )
    return problems


MAX_VALUE_DEPTH = 8


def _bounded_json(value: Any, depth: int = 0) -> bool:
    """Plain JSON of bounded depth and finite numbers (a hostile ``default``
    or ``enum`` must not recurse the interpreter or hold NaN)."""
    if depth > MAX_VALUE_DEPTH:
        return False
    if isinstance(value, float):
        return value == value and value not in (float("inf"), float("-inf"))
    if isinstance(value, (str, int, bool)) or value is None:
        return True
    if isinstance(value, list):
        return all(_bounded_json(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return all(
            isinstance(k, str) and _bounded_json(v, depth + 1) for k, v in value.items()
        )
    return False


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _type_ok(kind: str, value: Any) -> bool:
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return _is_number(value)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "array":
        return isinstance(value, list)
    return isinstance(value, dict)


def validate_instance(
    schema: Mapping[str, Any], value: Any, path: str = "args"
) -> list[str]:
    """Problems with ``value`` against a (valid) ``schema``."""
    kind = schema["type"]
    if not _type_ok(kind, value):
        return [f"{path} must be a {kind}, got {type(value).__name__}"]
    problems: list[str] = []
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path} must be one of {schema['enum']}")
    if kind in ("integer", "number"):
        if "minimum" in schema and value < schema["minimum"]:
            problems.append(f"{path} must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            problems.append(f"{path} must be <= {schema['maximum']}")
    if kind == "string":
        if "minLength" in schema and len(value) < schema["minLength"]:
            problems.append(
                f"{path} must have at least {schema['minLength']} characters"
            )
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            problems.append(
                f"{path} must have at most {schema['maxLength']} characters"
            )
    if kind == "array":
        if "minItems" in schema and len(value) < schema["minItems"]:
            problems.append(f"{path} must have at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            problems.append(f"{path} must have at most {schema['maxItems']} items")
        if "items" in schema:
            for index, item in enumerate(value):
                problems += validate_instance(schema["items"], item, f"{path}[{index}]")
    if kind == "object":
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                problems.append(f"{path}.{name} is required")
        for name, item in value.items():
            if name in properties:
                problems += validate_instance(properties[name], item, f"{path}.{name}")
            elif not schema.get("additionalProperties", False):
                problems.append(
                    f"{path}.{name} is not a declared argument "
                    f"(declared: {sorted(properties)})"
                )
    return problems


def with_defaults(schema: Mapping[str, Any], args: Mapping[str, Any]) -> dict[str, Any]:
    """``args`` plus the ``default`` of each declared property it leaves out."""
    filled = dict(args)
    for name, child in schema.get("properties", {}).items():
        if name not in filled and "default" in child:
            filled[name] = child["default"]
    return filled


__all__ = [
    "KEYWORDS",
    "canonical_json",
    "validate_instance",
    "validate_schema",
    "with_defaults",
]
