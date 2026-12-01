"""Declared test expectations: what a tool's output must look like.

An author supplies ``expect`` for each declared test; the gate runs the tool
and ``check_expectation`` lists every mismatch. Supported keys:

- ``context``: the result text equals this exactly
- ``contains`` / ``not_contains``: a string (or list of strings) found / absent
- ``extra_kwargs``: each given key is present with an equal value (subset match)
"""

from __future__ import annotations

from typing import Any, Mapping

EXPECT_KEYS = ("context", "contains", "not_contains", "extra_kwargs")


def validate_expect(expect: Any) -> list[str]:
    """Problems with an ``expect`` mapping (empty when usable)."""
    if not isinstance(expect, dict) or not expect:
        return ["expect must be a non-empty object"]
    problems = []
    for key, value in expect.items():
        if key not in EXPECT_KEYS:
            problems.append(f"expect.{key} is not a check (use {list(EXPECT_KEYS)})")
        elif key == "context" and not isinstance(value, str):
            problems.append("expect.context must be a string")
        elif key in ("contains", "not_contains") and not (
            isinstance(value, str)
            or (
                isinstance(value, list)
                and value
                and all(isinstance(v, str) for v in value)
            )
        ):
            problems.append(f"expect.{key} must be a string or a list of strings")
        elif key == "extra_kwargs" and not (isinstance(value, dict) and value):
            problems.append("expect.extra_kwargs must be a non-empty object")
    return problems


def _strings(value: Any) -> list[str]:
    return [value] if isinstance(value, str) else list(value)


def check_expectation(
    expect: Mapping[str, Any], context: str, extra_kwargs: Mapping[str, Any]
) -> list[str]:
    """Every way ``context``/``extra_kwargs`` miss ``expect`` (empty: all met)."""
    misses: list[str] = []
    if "context" in expect and context != expect["context"]:
        misses.append(f"context was {_clip(context)!r}, expected {expect['context']!r}")
    for needle in _strings(expect.get("contains", [])):
        if needle not in context:
            misses.append(
                f"context does not contain {needle!r} (was {_clip(context)!r})"
            )
    for needle in _strings(expect.get("not_contains", [])):
        if needle in context:
            misses.append(f"context contains {needle!r} but must not")
    for key, wanted in expect.get("extra_kwargs", {}).items():
        if key not in extra_kwargs:
            misses.append(f"extra_kwargs has no {key!r}")
        elif extra_kwargs[key] != wanted:
            misses.append(f"extra_kwargs[{key!r}] was {_clip(extra_kwargs[key])!r}")
    return misses


def _clip(value: Any, limit: int = 200) -> Any:
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


__all__ = ["EXPECT_KEYS", "check_expectation", "validate_expect"]
