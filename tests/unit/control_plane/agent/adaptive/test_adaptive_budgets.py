"""Nothing the model submits is unbounded: a tool's description and schema ride
along on every model call, its tests live in the log forever, and the number of
tools and versions decides how big the bound tool list and the log get."""

import json

import pytest
from conftest import ADD_CODE, add_spec  # noqa: E402

from control_plane.agent.adaptive.domain.tool import (
    MAX_DESCRIPTION_CHARS,
    MAX_SCHEMA_CHARS,
    MAX_TEST_CHARS,
    MAX_TESTS_SUBMITTED,
)
from control_plane.agent.adaptive.forge import MAX_ACTIVE_TOOLS, MAX_VERSIONS_PER_TOOL


class TestSizeBudgets:
    async def test_a_huge_description_is_refused(self, forge):
        reply = await forge.handle(
            add_spec(description="x" * (MAX_DESCRIPTION_CHARS + 1))
        )
        assert not reply["ok"] and "description" in reply["error"]["message"]

    async def test_a_huge_schema_is_refused(self, forge):
        schema = {
            "type": "object",
            "properties": {
                f"p{i}": {"type": "string", "description": "d" * 400} for i in range(18)
            },
        }
        assert len(json.dumps(schema)) > MAX_SCHEMA_CHARS
        reply = await forge.handle(
            add_spec(
                args_schema=schema,
                tests=[{"name": "t", "args": {}, "expect": {"contains": "3"}}],
            )
        )
        assert not reply["ok"] and "args_schema" in reply["error"]["message"]

    async def test_a_huge_test_is_refused(self, forge):
        big = {
            "name": "t",
            "args": {"a": 1, "b": 2},
            "expect": {"contains": "x" * (MAX_TEST_CHARS + 1)},
        }
        reply = await forge.handle(add_spec(tests=[big]))
        assert not reply["ok"] and "limit" in reply["error"]["message"]

    async def test_a_flood_of_tests_is_refused_before_any_is_built(self, forge):
        tests = [
            {"name": f"t{i}", "args": {"a": 1, "b": 2}, "expect": {"context": "3"}}
            for i in range(MAX_TESTS_SUBMITTED + 1)
        ]
        reply = await forge.handle(add_spec(tests=tests))
        assert not reply["ok"] and reply["error"]["code"] == "invalid_request"

    async def test_normal_sizes_still_pass(self, forge):
        assert (await forge.handle(add_spec(description="x" * MAX_DESCRIPTION_CHARS)))[
            "ok"
        ]


class TestCountBudgets:
    async def test_the_catalog_has_a_ceiling(self, forge):
        for i in range(MAX_ACTIVE_TOOLS):
            assert (await forge.handle(add_spec(name=f"tool_number_{i:03d}")))["ok"]
        reply = await forge.handle(add_spec(name="one_too_many"))
        assert not reply["ok"] and reply["error"]["code"] == "not_permitted"
        assert "delete" in reply["error"]["hint"]
        # making room works
        assert (await forge.handle({"op": "delete", "name": "tool_number_000"}))["ok"]
        assert (await forge.handle(add_spec(name="one_too_many")))["ok"]

    async def test_failed_attempts_cannot_grow_a_tool_log_without_bound(self, forge):
        assert (await forge.handle(add_spec()))["ok"]
        refused = 0
        for i in range(MAX_VERSIONS_PER_TOOL + 5):
            reply = await forge.handle(
                {
                    "op": "update",
                    "name": "add_numbers",
                    "code": "import os\n" + ADD_CODE + f"# {i}\n",
                }
            )
            refused += reply["ok"] is False
            if reply["error"]["code"] == "not_permitted":
                break
        else:
            pytest.fail("the log grew without a ceiling")
        assert "versions" in reply["error"]["message"]
