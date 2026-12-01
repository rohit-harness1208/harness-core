"""Turn a tenant's session_extract.json ``fields`` into a JSON Schema (for the
LLM's structured output) + the set of tool-sourced field names (for the id
guardrail). Pure — no I/O, no LLM.

Config field spec:
  scalar  {"type":"string|integer|number|boolean|date", "instruction"?, "from_tool"?}
  enum    {"type":"enum", "values":[...], "instruction"?, "from_tool"?}
  object  {"type":"object", "properties":{name->spec}, "instruction"?}
  array   {"type":"array", "item":{name->spec}, "instruction"?}

``from_tool: true`` marks a field whose value MUST come from the run's tool-call
results (an id the tools resolved) — the engine nulls it if the LLM emits a value
not present in the tool data.

Copied from ``libs/session_extract/schema_builder.py``, unchanged.
"""

from typing import Any

# config "type" → JSON Schema (type, extra). "date" is a string with a hint.
_SCALARS = {
    "string": ("string", {}),
    "integer": ("integer", {}),
    "number": ("number", {}),
    "boolean": ("boolean", {}),
    "date": ("string", {"format": "date"}),
}


def _field_schema(spec: dict) -> dict:
    ftype = (spec or {}).get("type", "string")
    instruction = (spec or {}).get("instruction")

    if ftype == "enum":
        schema: dict[str, Any] = {
            "type": "string",
            "enum": list(spec.get("values", [])),
        }
    elif ftype == "object":
        props = (spec or {}).get("properties", {}) or {}
        schema = {
            "type": "object",
            "properties": {k: _field_schema(v) for k, v in props.items()},
        }
    elif ftype == "array":
        item = (spec or {}).get("item", {}) or {}
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {k: _field_schema(v) for k, v in item.items()},
            },
        }
    else:
        base, extra = _SCALARS.get(ftype, ("string", {}))
        schema = {"type": base, **extra}

    if instruction:
        schema["description"] = instruction
    return schema


def build_schema(config: dict) -> dict:
    """config → a JSON Schema object whose properties mirror the payload shape."""
    fields = (config or {}).get("fields", {}) or {}
    return {
        "title": "SessionExtract",
        "type": "object",
        "properties": {name: _field_schema(spec) for name, spec in fields.items()},
    }


def tool_sourced_names(config: dict) -> set[str]:
    """Field names (at any depth) flagged ``from_tool: true`` — their emitted value
    must appear in the run's tool-call data or be nulled by the engine."""
    names: set[str] = set()

    def walk(fields: dict) -> None:
        for name, spec in (fields or {}).items():
            spec = spec or {}
            if spec.get("from_tool"):
                names.add(name)
            if spec.get("type") == "object":
                walk(spec.get("properties", {}))
            elif spec.get("type") == "array":
                walk(spec.get("item", {}))

    walk((config or {}).get("fields", {}))
    return names
