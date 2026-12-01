"""Security review: hostile-size and hostile-shape inputs through the forge.

A hostile model (or a poisoned tool result steering it) must get a structured
refusal, never an uncaught exception, a hang, or unbounded memory.
"""

import time

import pytest
from conftest import ADD_SCHEMA, add_spec  # noqa: E402


def nest(depth, leaf=1):
    value = leaf
    for _ in range(depth):
        value = [value]
    return value


def nest_dict(depth):
    value = {}
    for _ in range(depth):
        value = {"a": value}
    return value


HOSTILE = {
    "deep_enum": lambda: add_spec(
        args_schema={
            "type": "object",
            "properties": {"a": {"type": "integer", "enum": [nest(50_000)]}},
        }
    ),
    "deep_default": lambda: add_spec(
        args_schema={
            "type": "object",
            "properties": {"a": {"type": "array", "default": nest(50_000)}},
        }
    ),
    "deep_test_args": lambda: add_spec(
        tests=[{"name": "t", "args": {"a": nest(50_000), "b": 1}, "expect": {}}]
    ),
    "deep_io": lambda: add_spec(
        capabilities=["io.mediated"], io={"hosts": [], "fixtures": [nest_dict(50_000)]}
    ),
    "deep_expect": lambda: add_spec(
        tests=[{"name": "t", "args": {"a": 1, "b": 2}, "expect": nest_dict(50_000)}]
    ),
    "huge_description": lambda: add_spec(description="x" * 5_000_000),
    "huge_code": lambda: add_spec(code="#" * 5_000_000),
    "huge_enum_list": lambda: add_spec(
        args_schema={
            "type": "object",
            "properties": {"a": {"type": "integer", "enum": list(range(500_000))}},
        }
    ),
    "many_tests": lambda: add_spec(
        tests=[
            {"name": f"t{i}", "args": {"a": 1, "b": 2}, "expect": {}}
            for i in range(50_000)
        ]
    ),
    "nan_default": lambda: add_spec(
        args_schema={
            "type": "object",
            "properties": {"a": {"type": "number", "default": float("nan")}},
        }
    ),
    "big_int": lambda: add_spec(
        tests=[{"name": "t", "args": {"a": 10**5000, "b": 1}, "expect": {}}]
    ),
    "nul_name": lambda: add_spec(name="a\x00b"),
    "unicode_name": lambda: add_spec(name="ａdd"),
}


@pytest.mark.parametrize("name", HOSTILE)
async def test_sec05_hostile_create_is_refused_not_crashed(name, forge):
    """MEDIUM: structurally hostile requests return a structured error quickly."""
    spec = HOSTILE[name]()
    started = time.monotonic()
    reply = await forge.handle(spec)
    assert time.monotonic() - started < 10
    assert isinstance(reply, dict) and "ok" in reply
    assert reply["ok"] is False or name in {"nan_default"}, reply
    if not reply["ok"]:
        assert reply["error"]["code"] != "internal_error", reply["error"]


async def test_sec05_deep_args_at_call_time(forge, belt):
    """MEDIUM: an enormously nested call argument must not raise out of the tool."""
    await forge.handle(
        add_spec(
            args_schema={
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "additionalProperties": True,
            },
            tests=[{"name": "t", "args": {"a": 1}, "expect": {"contains": ""}}],
            code="def run(args, ctx):\n    return {'context': 'x', 'extra_kwargs': {}}\n",
        )
    )
    snapshot = await belt.snapshot()
    tool = next(t for t in snapshot.tools if t.name == "add_numbers")
    reply = await tool.run({"a": 1, "z": nest(50_000)})
    assert isinstance(reply, dict)
    assert ADD_SCHEMA
