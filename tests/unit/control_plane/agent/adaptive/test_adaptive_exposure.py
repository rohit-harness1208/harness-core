"""Exposure: the meta-tool and created tools as harness tools, the stable
toolbelt, identity injection, and the record-before-run ordering."""

import json
from types import SimpleNamespace

from conftest import ADD_CODE, add_spec  # noqa: E402

from control_plane.agent.adaptive.domain.events import ToolCall, ToolResult
from control_plane.agent.adaptive.exposure import FORGE_NAME, AdaptiveTool
from control_plane.agent.adaptive.testing import FaultyStore
from control_plane.agent.context.builder import build_context
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.tools.base import BaseTool
from control_plane.agent.tools.runner import ToolRunner


class Echo(BaseTool):
    name = "session_echo"

    async def run(self, args, config=None):
        return {"context": "echo", "extra_kwargs": {}}


def names(snapshot):
    return [tool.name for tool in snapshot.tools]


class TestForgeTool:
    async def test_is_one_langchain_tool_with_the_op_enum(self, belt):
        snapshot = await belt.snapshot()
        tool = snapshot.tools[0].as_langchain()
        assert tool.name == FORGE_NAME
        schema = tool.tool_call_schema
        assert schema["required"] == ["op"]
        assert set(schema["properties"]["op"]["enum"]) == {
            "create",
            "read",
            "list",
            "update",
            "delete",
            "test",
            "rollback",
        }

    async def test_there_is_no_artifact_op_or_card_field(self, belt):
        snapshot = await belt.snapshot()
        schema = snapshot.tools[0].as_langchain().tool_call_schema
        assert "artifact" not in schema["properties"]["op"]["enum"]
        assert not {"artifact_id", "source", "patches", "mutates", "kind"} & set(
            schema["properties"]
        )
        out = await snapshot.tools[0].run({"op": "artifact", "source": "<p>x</p>"})
        assert "unknown op" in out["context"]
        assert "ui_artifact" not in out["extra_kwargs"]

    async def test_read_only_session_offers_only_read_ops(self, services, context):
        services.writes = False
        belt = services.toolbelt(context)
        schema = (await belt.snapshot()).tools[0].as_langchain().tool_call_schema
        assert set(schema["properties"]["op"]["enum"]) == {"read", "list", "test"}

    async def test_result_is_json_with_a_machine_readable_meta(self, belt):
        tool = (await belt.snapshot()).tools[0]
        out = await tool.run(add_spec())
        body = json.loads(out["context"])
        assert body["ok"] and out["extra_kwargs"]["adaptive"] == {
            "op": "create",
            "ok": True,
            "tool": "add_numbers",
            "version": 1,
        }
        bad = await tool.run({"op": "read", "name": "ghost_tool"})
        assert (
            json.loads(bad["context"])["error"]["code"] == "tool_not_found"
            and bad["extra_kwargs"]["adaptive"]["ok"] is False
        )


class TestToolbelt:
    async def test_created_tool_appears_next_round_in_stable_order(
        self, services, context
    ):
        belt = services.toolbelt(context, [Echo()])
        first = await belt.snapshot()
        assert names(first) == ["tool", "session_echo"]
        assert (
            await belt.snapshot() is first
        )  # unchanged catalog: same object, same token
        forge = first.tools[0]
        await forge.run(add_spec(name="zeta_tool"))
        await forge.run(add_spec(name="alpha_tool"))
        second = await belt.snapshot()
        assert second.token != first.token
        assert names(second) == ["tool", "session_echo", "alpha_tool", "zeta_tool"]
        assert await belt.snapshot() is second

    async def test_run_events_do_not_change_the_token(self, belt):
        snapshot = await belt.snapshot()
        await snapshot.tools[0].run(add_spec())
        before = await belt.snapshot()
        await before.tools[1].run({"a": 1, "b": 2})
        assert (await belt.snapshot()).token == before.token

    async def test_update_delete_and_rollback_move_the_token(self, belt):
        forge = (await belt.snapshot()).tools[0]
        await forge.run(add_spec())
        token = (await belt.snapshot()).token
        await forge.run(
            {"op": "update", "name": "add_numbers", "description": "Changed text."}
        )
        t2 = (await belt.snapshot()).token
        await forge.run({"op": "delete", "name": "add_numbers"})
        snap = await belt.snapshot()
        assert names(snap) == ["tool"] and len({token, t2, snap.token}) == 3

    async def test_a_created_tool_cannot_shadow_a_session_tool(self, services, context):
        belt = services.toolbelt(context, [Echo()])
        forge = (await belt.snapshot()).tools[0]
        result = json.loads((await forge.run(add_spec(name="session_echo")))["context"])
        assert result["error"]["code"] == "invalid_name"

    async def test_catalogs_are_per_user(self, services, context):
        one = services.toolbelt(context)
        two = services.toolbelt(
            SimpleNamespace(tenant_id="tenant-a", user_id="user-2", run_id="r")
        )
        await (await one.snapshot()).tools[0].run(add_spec())
        assert names(await one.snapshot()) == ["tool", "add_numbers"]
        assert names(await two.snapshot()) == ["tool"]

    async def test_no_user_means_no_writes(self, services):
        belt = services.toolbelt(
            SimpleNamespace(tenant_id="tenant-a", user_id=None, run_id="r")
        )
        forge = (await belt.snapshot()).tools[0]
        out = json.loads((await forge.run(add_spec()))["context"])
        assert out["error"]["code"] == "not_permitted"

    async def test_tools_become_langchain_tools_with_their_schema(self, belt):
        forge = (await belt.snapshot()).tools[0]
        await forge.run(add_spec())
        tool = (await belt.snapshot()).tools[1].as_langchain()
        assert tool.name == "add_numbers" and tool.description == "Add two integers."
        assert tool.tool_call_schema["required"] == ["a", "b"]
        assert await tool.ainvoke({"a": 2, "b": 3}) == {
            "context": "5",
            "extra_kwargs": {
                "adaptive_call": {"tool": "add_numbers", "version": 1, "revision": 1}
            },
        }


def chat_context():
    return build_context(
        RunRequest(
            message=None,
            tenant_id="tenant-a",
            user_id="user-1",
            provider_user_id="rep-9",
            session_id="s1",
            run_id="run-1",
        )
    )


NEEDS_CODE = "import json\ndef run(args, ctx):\n    return {'context': json.dumps(ctx, sort_keys=True)}\n"


class TestIdentityInjection:
    async def make(self, belt, needs):
        forge = (await belt.snapshot()).tools[0]
        spec = add_spec(
            name="whoami_tool",
            description="Shows who is asking.",
            args_schema={"type": "object", "properties": {}},
            code=NEEDS_CODE,
            needs=needs,
            tests=[
                {
                    "name": "t",
                    "args": {},
                    "expect": {"contains": "user"},
                    "ctx": {need: "x" for need in needs},
                }
            ],
        )
        result = json.loads((await forge.run(spec))["context"])
        assert result["ok"], result
        return (await belt.snapshot()).tools[-1]

    async def test_declared_needs_are_filled_by_the_injector_not_the_model(self, belt):
        tool = await self.make(belt, ["user", "tenant"])
        assert tool.needs == {"_ctx_user": "user", "_ctx_tenant": "tenant"}
        ctx = chat_context()
        call = {
            "name": "whoami_tool",
            "args": {"_ctx_user": "attacker", "_ctx_tenant": "other"},
            "id": "c1",
        }
        (message,) = await ToolRunner().run_calls(
            [call], [], ctx, {"whoami_tool": tool}
        )
        assert json.loads(message.content) == {"tenant": "tenant-a", "user": "user-1"}

    async def test_undeclared_values_never_reach_the_tool(self, belt):
        tool = await self.make(belt, ["user"])
        call = {
            "name": "whoami_tool",
            "args": {"_ctx_tenant": "x", "_ctx_selected_rep": "y"},
            "id": "c1",
        }
        (message,) = await ToolRunner().run_calls(
            [call], [], chat_context(), {"whoami_tool": tool}
        )
        assert json.loads(message.content) == {"user": "user-1"}

    async def test_needs_the_harness_cannot_inject_safely_are_refused(self, belt):
        forge = (await belt.snapshot()).tools[0]
        result = json.loads(
            (await forge.run(add_spec(needs=["conversation"])))["context"]
        )
        assert result["error"]["violations"][0]["rule"] == "need_not_allowed"


class TestCallRecording:
    async def make(self, services, context):
        belt = services.toolbelt(context)
        await (await belt.snapshot()).tools[0].run(add_spec())
        return belt, (await belt.snapshot()).tools[1]

    async def test_call_and_result_are_recorded_in_order(self, services, context):
        belt, tool = await self.make(services, context)
        await tool.run({"a": 1, "b": 2})
        log = await services.store.read_log(belt.scope)
        tail = [e for e in log if e.type in ("tool_call", "tool_result")]
        assert [e.type for e in tail] == ["tool_call", "tool_result"]
        call, result = tail[0].body, tail[1].body
        assert (
            isinstance(call, ToolCall)
            and call.tool == "add_numbers"
            and call.version == 1
            and call.op_class == "read"
        )
        assert (
            isinstance(result, ToolResult)
            and result.call_id == call.call_id
            and result.ok
            and result.summary == "3"
        )
        assert len(call.args_hash) == 64

    async def test_no_record_no_run(self, services, context, sandbox):
        belt, tool = await self.make(services, context)
        services.store = FaultyStore(
            services.store, lambda events: events[-1].body.TYPE == "tool_call"
        )
        tool.recorder.store = services.store
        runs = sandbox.runs
        out = json.loads((await tool.run({"a": 1, "b": 2}))["context"])
        assert out["error"]["kind"] == "not_recorded" and sandbox.runs == runs

    async def test_a_lost_result_record_never_turns_success_into_failure(
        self, services, context
    ):
        belt, tool = await self.make(services, context)
        flaky = FaultyStore(
            services.store, lambda events: events[-1].body.TYPE == "tool_result"
        )
        tool.recorder.store = flaky
        out = await tool.run({"a": 1, "b": 2})
        assert out["context"] == "3" and tool.recorder.held == 1
        flaky.fail = lambda events: False
        assert await tool.recorder.flush() and tool.recorder.held == 0
        types = [e.type for e in await services.store.read_log(belt.scope)]
        assert types.count("tool_result") == 1

    async def test_held_events_ride_the_next_append(self, services, context):
        belt, tool = await self.make(services, context)
        flaky = FaultyStore(
            services.store, lambda events: events[-1].body.TYPE == "tool_result"
        )
        tool.recorder.store = flaky
        await tool.run({"a": 1, "b": 2})
        flaky.fail = lambda events: False
        await tool.run({"a": 2, "b": 2})
        assert tool.recorder.held == 0
        results = [
            e
            for e in await services.store.read_log(belt.scope)
            if e.type == "tool_result"
        ]
        assert len(results) == 2

    async def test_flush_with_nothing_held_and_while_failing(self, services, context):
        belt, tool = await self.make(services, context)
        assert await tool.recorder.flush()
        flaky = FaultyStore(services.store, lambda events: True)
        tool.recorder.store = flaky
        await tool.recorder.record(ToolResult(call_id="x"))
        assert tool.recorder.held == 1 and not await tool.recorder.flush()

    async def test_bad_arguments_get_the_schema_back(self, services, context):
        belt = services.toolbelt(context)
        forge = (await belt.snapshot()).tools[0]
        await forge.run(add_spec())
        tool = (await belt.snapshot()).tools[1]
        bad = await tool.run({"a": "x", "b": 2})
        body = json.loads(bad["context"])
        assert (
            not body["ok"]
            and body["error"]["kind"] == "invalid_args"
            and "arguments schema" in body["error"]["hint"]
        )
        assert bad["extra_kwargs"] == {}

    async def test_a_runtime_failure_carries_the_code_and_points_to_update(
        self, services, context
    ):
        belt = services.toolbelt(context)
        forge = (await belt.snapshot()).tools[0]
        code = "def run(args, ctx):\n    return {'context': str(1 / args['b'])}\n"
        await forge.run(
            add_spec(
                code=code,
                tests=[
                    {
                        "name": "ok",
                        "args": {"a": 1, "b": 2},
                        "expect": {"context": "0.5"},
                    }
                ],
            )
        )
        tool = (await belt.snapshot()).tools[1]
        body = json.loads((await tool.run({"a": 1, "b": 0}))["context"])
        # the code is in the reply, so the fix needs no read round
        assert body["error"]["code"] == code
        assert "op='update'" in body["error"]["hint"]

    async def test_a_huge_tool_is_not_echoed_on_failure(self, services, context):
        belt = services.toolbelt(context)
        forge = (await belt.snapshot()).tools[0]
        pad = "# " + "x" * 7000 + "\n"
        code = pad + "def run(args, ctx):\n    return {'context': str(1 / args['b'])}\n"
        await forge.run(
            add_spec(
                code=code,
                tests=[
                    {
                        "name": "ok",
                        "args": {"a": 1, "b": 2},
                        "expect": {"context": "0.5"},
                    }
                ],
            )
        )
        tool = (await belt.snapshot()).tools[1]
        body = json.loads((await tool.run({"a": 1, "b": 0}))["context"])
        assert "code" not in body["error"]
        assert "op='read'" in body["error"]["hint"]

    async def test_preload_is_the_list_result_for_a_small_catalog(
        self, services, context
    ):
        belt = services.toolbelt(context)
        assert json.loads(await belt.preload())["count"] == 0
        forge = (await belt.snapshot()).tools[0]
        await forge.run(add_spec())
        text = await belt.preload()
        listed = json.loads((await forge.run({"op": "list"}))["context"])
        got = json.loads(text)
        assert got["count"] == 1 == listed["count"]
        # a small catalog also carries the tool's code (no read round needed)
        assert "def run" in got["tools"][0].pop("code")
        assert got == listed

    async def test_preload_is_skipped_for_a_big_catalog(
        self, services, context, monkeypatch
    ):
        import control_plane.agent.adaptive.exposure as exposure

        monkeypatch.setattr(exposure, "PRELOAD_MAX_TOOLS", 0)
        belt = services.toolbelt(context)
        forge = (await belt.snapshot()).tools[0]
        await forge.run(add_spec())
        assert await belt.preload() is None

    async def test_a_tool_that_breaks_later_reports_the_line(self, services, context):
        belt = services.toolbelt(context)
        forge = (await belt.snapshot()).tools[0]
        code = "def run(args, ctx):\n    if args['a'] > 5:\n        return {'context': str(1 / 0)}\n    return {'context': 'fine'}\n"
        await forge.run(
            add_spec(
                code=code,
                tests=[
                    {
                        "name": "ok",
                        "args": {"a": 1, "b": 1},
                        "expect": {"context": "fine"},
                    }
                ],
            )
        )
        tool = (await belt.snapshot()).tools[1]
        body = json.loads((await tool.run({"a": 9, "b": 1}))["context"])
        assert (
            body["error"]["kind"] == "exception"
            and body["error"]["line"] == 3
            and "ZeroDivisionError" in body["error"]["message"]
        )


def test_adaptive_tool_is_a_base_tool():
    assert issubclass(AdaptiveTool, BaseTool) and ADD_CODE
