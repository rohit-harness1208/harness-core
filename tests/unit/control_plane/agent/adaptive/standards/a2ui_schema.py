"""Test harness: validate A2UI v1.0 messages against the official JSON schemas.

The schemas are vendored under ``fixtures/a2ui_v1_0`` (Apache-2.0). The official
runner (``specification/v1_0/test/run_tests.py``) validates with ajv after copying a
catalog over ``catalog.json``; this does the same with python-jsonschema and a
``referencing`` registry, so any catalog (the basic one, or one generated from a
client catalog) can be plugged in.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Optional

# The spec's UAX #31 patterns use ECMA-262 \\p{L}; python's ``re`` lacks it, so the
# schema library is pointed at the ``regex`` module (same API) for this harness.
import jsonschema._keywords as _kw  # noqa: E402
import jsonschema._utils as _ut  # noqa: E402
import regex
from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

_kw.re = regex
_ut.re = regex
_Validator = Draft202012Validator

FIXTURES = Path(__file__).parent / "fixtures" / "a2ui_v1_0"
BASE = "https://a2ui.org/specification/v1_0/"


def load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text())


def basic_catalog() -> dict[str, Any]:
    return load("basic_catalog.json")


def _alias(catalog: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(catalog))
    out["$id"] = BASE + "catalog.json"  # what agent_to_renderer.json refers to
    return out


def registry(catalog: Optional[Mapping[str, Any]] = None) -> Registry:
    reg: Registry = Registry()
    for name in (
        "agent_to_renderer",
        "common_types",
        "catalog_definition",
        "renderer_to_agent",
    ):
        schema = load(f"{name}.json")
        reg = reg.with_resource(
            schema["$id"], Resource.from_contents(schema, DRAFT202012)
        )
    cat = _alias(catalog if catalog is not None else basic_catalog())
    return reg.with_resource(cat["$id"], Resource.from_contents(cat, DRAFT202012))


def validator(
    schema_name: str = "agent_to_renderer.json",
    catalog: Optional[Mapping[str, Any]] = None,
):
    # ``format`` is an assertion here, as in the official runner (ajv-formats); ``uri`` is
    # RFC 3986 via rfc3986-validator.
    return _Validator(
        load(schema_name), registry=registry(catalog), format_checker=FormatChecker()
    )


def errors(
    message: Any,
    schema_name: str = "agent_to_renderer.json",
    catalog: Optional[Mapping[str, Any]] = None,
) -> list[str]:
    found = sorted(
        validator(schema_name, catalog).iter_errors(message), key=lambda e: list(e.path)
    )
    return [f"{'/'.join(map(str, e.absolute_path))}: {e.message[:200]}" for e in found]
