"""Mistakes weaker models make against the ``tool`` meta-tool, and what they get
back. Every refusal must be machine-readable and say what to do next, with no
model-specific logic: the same answer serves every model.

The mistakes are the ones seen in the live model comparison
(``adaptive-experiments/MODELS.md``): JSON text where an object belongs,
calling the meta-tool as if it were the created tool, a second tool for the
same job, a version number read as a failure, the same failing call repeated,
and colors that are not design tokens.
"""

import json

import pytest
from conftest import ADD_CODE, ADD_SCHEMA, add_spec  # noqa: E402

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.outputs import check_html

TOKENS = DesignSystem((("color-fg", "#111"), ("space-2", "8px")), ("Card",))


def error(result):
    assert not result["ok"], result
    return result["error"]


class TestSchemaMistakes:
    @pytest.mark.parametrize(
        "schema",
        [{"type": "str"}, {"type": "object", "properties": {"a": "integer"}}],
    )
    async def test_an_invalid_schema_is_refused_with_an_example(self, forge, schema):
        err = error(await forge.handle(add_spec(args_schema=schema)))
        assert err["code"] == "invalid_request" and "e.g." in err["hint"]

    async def test_schema_as_json_text_says_to_send_the_object(self, forge):
        err = error(await forge.handle(add_spec(args_schema=json.dumps(ADD_SCHEMA))))
        assert "not its JSON text" in err["hint"] and "e.g." in err["hint"]

    async def test_tests_as_text_get_an_example(self, forge):
        err = error(await forge.handle(add_spec(tests="adds two numbers")))
        assert '"expect"' in err["hint"]

    async def test_test_args_as_text_get_an_example(self, forge):
        bad = [{"name": "t", "args": '{"a": 1}', "expect": {"contains": "1"}}]
        err = error(await forge.handle(add_spec(tests=bad)))
        assert "not JSON text" in err["hint"]

    @pytest.mark.parametrize("expect", ["3", {"extra_kwargs": {}}, {"equals": "3"}])
    async def test_a_bad_expect_lists_the_checks_that_exist(self, forge, expect):
        bad = [{"name": "t", "args": {"a": 1, "b": 2}, "expect": expect}]
        err = error(await forge.handle(add_spec(tests=bad)))
        assert "contains" in err["hint"] and "context" in err["hint"]


class TestCallingTheMetaTool:
    async def test_a_created_tool_called_through_tool_says_call_it_by_name(self, forge):
        await forge.handle(add_spec())
        err = error(await forge.handle({"name": "add_numbers", "args": {"a": 1}}))
        assert "by its own name" in err["hint"]

    async def test_test_with_args_points_at_declared_tests(self, forge):
        await forge.handle(add_spec())
        err = error(
            await forge.handle(
                {"op": "test", "name": "add_numbers", "args": {"a": 1, "b": 2}}
            )
        )
        assert "by its own name" in err["hint"] and "tests=" in err["hint"]


class TestDuplicates:
    async def test_same_name_says_update(self, forge):
        await forge.handle(add_spec())
        err = error(await forge.handle(add_spec()))
        assert err["code"] == "already_exists" and "op='update'" in err["hint"]

    async def test_same_code_under_another_name_is_not_a_second_tool(self, forge):
        await forge.handle(add_spec())
        twin = add_spec(name="sum_two_numbers", code=ADD_CODE + "\n\n")
        err = error(await forge.handle(twin))
        assert err["code"] == "already_exists"
        assert "add_numbers" in err["message"] and "call 'add_numbers'" in err["hint"]
        catalog = (await forge.store.load(forge.scope)).records
        assert list(catalog) == ["add_numbers"]

    async def test_different_code_is_a_different_tool(self, forge):
        await forge.handle(add_spec())
        other = add_spec(name="sum_two", code=ADD_CODE + "# other\n")
        assert (await forge.handle(other))["ok"]


class TestVersionNumbers:
    async def test_a_first_working_tool_that_is_v2_is_explained(self, forge):
        bad = add_spec(
            tests=[{"name": "w", "args": {"a": 1, "b": 2}, "expect": {"context": "4"}}]
        )
        assert not (await forge.handle(bad))["ok"]
        result = await forge.handle(add_spec())
        assert result["ok"] and result["tool"]["version"] == 2
        assert "first version that works" in result["note"]

    async def test_a_plain_v1_has_no_such_note(self, forge):
        result = await forge.handle(add_spec())
        assert "first version that works" not in result["note"]


class TestRepeatedFailure:
    async def test_the_second_identical_failure_says_so(self, belt, forge):
        broken = add_spec(
            name="boom",
            code="def run(args, ctx):\n    if args.get('a') == 7:\n"
            "        return {'context': str(1 // 0), 'extra_kwargs': {}}\n"
            "    return {'context': str(args['a'] + args['b']), 'extra_kwargs': {}}\n",
        )
        assert (await forge.handle(broken))["ok"]
        tool = next(t for t in (await belt.snapshot()).tools if t.name == "boom")
        first = json.loads((await tool.run({"a": 7, "b": 1}))["context"])
        again = json.loads((await tool.run({"a": 7, "b": 1}))["context"])
        assert not first["ok"] and not again["ok"]
        assert "failed" not in first["error"]["hint"].split("inspect")[0]
        assert "failed 2 times" in again["error"]["hint"]
        assert "op='update'" in again["error"]["hint"]


class TestCallThrough:
    """A model that calls ``tool(name=..., <args>)`` instead of the function it
    was bound still gets its tool run, exactly as a direct call, with a note."""

    async def meta(self, belt, forge):
        assert (await forge.handle(add_spec()))["ok"]
        return (await belt.snapshot()).tools[0]  # the meta-tool

    async def test_a_call_without_op_that_names_a_tool_runs_it(self, belt, forge):
        meta = await self.meta(belt, forge)
        out = await meta.run({"name": "add_numbers", "a": 2, "b": 3})
        assert out["context"].startswith("5\n") and "call it by name" in out["context"]

    async def test_args_nested_under_args_work_too(self, belt, forge):
        meta = await self.meta(belt, forge)
        out = await meta.run({"name": "add_numbers", "args": {"a": 2, "b": 3}})
        assert out["context"].startswith("5\n")

    async def test_an_op_always_wins(self, belt, forge):
        meta = await self.meta(belt, forge)
        out = json.loads(
            (await meta.run({"op": "read", "name": "add_numbers"}))["context"]
        )
        assert out["ok"] and out["op"] == "read"

    async def test_an_unknown_name_still_gets_the_hint(self, belt, forge):
        meta = await self.meta(belt, forge)
        out = json.loads((await meta.run({"name": "nope", "a": 1}))["context"])
        assert not out["ok"] and "by its own name" in out["error"]["hint"]


class TestDesignTokens:
    @pytest.mark.parametrize(
        "html, rule",
        [
            ('<div style="color:#fff">x</div>', "html_raw_color"),
            ('<div style="color:red">x</div>', "html_named_color"),
            ('<div style="color:var(--nope)">x</div>', "html_unknown_token"),
        ],
    )
    def test_every_non_token_color_is_refused_and_the_fix_names_the_tokens(
        self, html, rule
    ):
        found = check_html(html, TOKENS)
        assert found, html
        text = " ".join(f"{v.message} {v.hint}" for v in found)
        assert "color-fg" in text or "var(--" in text
