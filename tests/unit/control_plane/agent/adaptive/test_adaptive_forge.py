"""The ``tool`` meta-tool: every op, its failures (machine-readable, teaching)
and the transactional guarantees."""

import json

import pytest
from conftest import ADD_CODE, add_spec  # noqa: E402  (conftest helper)

from control_plane.agent.adaptive.domain.events import Actor
from control_plane.agent.adaptive.domain.report import GateReport, Violation
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import VersionStatus
from control_plane.agent.adaptive.ports import Gate
from control_plane.agent.adaptive.testing import FaultyStore

V2_CODE = (
    "def run(args, ctx):\n"
    "    total = args['a'] + args['b'] + args.get('c', 0)\n"
    "    return {'context': str(total), 'extra_kwargs': {}}\n"
)
V2_SCHEMA = {
    "type": "object",
    "properties": {
        "a": {"type": "integer"},
        "b": {"type": "integer"},
        "c": {"type": "integer", "default": 0},
    },
    "required": ["a", "b"],
}


async def active(forge, name="add_numbers"):
    return (await forge.store.load(forge.scope)).records[name].active


class TestCreate:
    async def test_create_activates_after_tests_pass(self, forge):
        result = await forge.handle(add_spec())
        assert (
            result["ok"]
            and result["tool"]["status"] == "active"
            and result["tool"]["version"] == 1
        )
        assert result["tests"] == {"passed": 1, "total": 1}
        assert (await active(forge)).name == "add_numbers"

    async def test_failing_test_is_rejected_and_nothing_serves(self, forge):
        spec = add_spec(
            tests=[
                {"name": "wrong", "args": {"a": 1, "b": 2}, "expect": {"context": "4"}}
            ]
        )
        result = await forge.handle(spec)
        assert not result["ok"] and result["error"]["code"] == "gate_rejected"
        assert result["error"]["stage"] == "tests" and "wrong" in json.dumps(
            result["error"]["tests"]
        )
        assert "next" in result["error"]
        record = (await forge.store.load(forge.scope)).records["add_numbers"]
        assert (
            record.active is None and record.entries[0].status is VersionStatus.REJECTED
        )

    async def test_a_rejected_name_can_be_retried(self, forge):
        await forge.handle(
            add_spec(
                tests=[
                    {"name": "w", "args": {"a": 1, "b": 2}, "expect": {"context": "4"}}
                ]
            )
        )
        result = await forge.handle(add_spec())
        assert result["ok"] and result["tool"]["version"] == 2

    async def test_forbidden_capability_is_refused_with_a_reason(self, forge):
        result = await forge.handle(add_spec(capabilities=["write.external"]))
        violation = result["error"]["violations"][0]
        assert (
            violation["rule"] == "capability_refused"
            and "not enabled" in violation["message"]
        )

    async def test_unknown_capability_is_a_request_error(self, forge):
        result = await forge.handle(add_spec(capabilities=["net.egress"]))
        assert (
            result["error"]["code"] == "unknown_capability"
            and "ui.html" in result["error"]["hint"]
        )

    async def test_static_violation_carries_line_and_hint(self, forge):
        result = await forge.handle(add_spec(code="import os\n" + ADD_CODE))
        violation = result["error"]["violations"][0]
        assert (
            violation["rule"] == "import"
            and violation["line"] == 1
            and violation["hint"]
        )

    async def test_duplicate_name_teaches_update(self, forge):
        await forge.handle(add_spec())
        result = await forge.handle(add_spec())
        assert (
            result["error"]["code"] == "already_exists"
            and "update" in result["error"]["hint"]
        )

    @pytest.mark.parametrize("name", ["tool", "Bad", "x"])
    async def test_bad_or_reserved_names(self, forge, name):
        assert (await forge.handle(add_spec(name=name)))["error"][
            "code"
        ] == "invalid_name"

    @pytest.mark.parametrize("missing", ["description", "args_schema", "code", "tests"])
    async def test_required_fields(self, forge, missing):
        spec = add_spec()
        del spec[missing]
        result = await forge.handle(spec)
        assert (
            result["error"]["code"] == "invalid_request"
            and missing in result["error"]["message"]
        )

    async def test_malformed_fields(self, forge):
        for patch in (
            {"needs": "user"},
            {"capabilities": [1]},
            {"tests": "x"},
            {"args_schema": []},
            {"tests": [5]},
            {"args_schema": {"type": "array"}},
            {"unknown_field": 1},
        ):
            result = await forge.handle(add_spec(**patch))
            assert result["error"]["code"] == "invalid_request", patch

    async def test_bad_ops(self, forge):
        assert (await forge.handle({"op": "explode"}))["error"][
            "code"
        ] == "invalid_request"
        assert (await forge.handle({}))["ok"] is False


class TestUpdate:
    async def test_update_in_place_with_a_new_parameter_makes_v2(self, forge):
        await forge.handle(add_spec())
        result = await forge.handle(
            {
                "op": "update",
                "name": "add_numbers",
                "args_schema": V2_SCHEMA,
                "code": V2_CODE,
                "tests": [
                    {
                        "name": "adds",
                        "args": {"a": 1, "b": 2},
                        "expect": {"context": "3"},
                    },
                    {
                        "name": "adds three",
                        "args": {"a": 1, "b": 2, "c": 4},
                        "expect": {"context": "7"},
                    },
                ],
                "reason": "add an optional third addend",
            }
        )
        assert (
            result["ok"] and result["tool"]["version"] == 2 and result["replaced"] == 1
        )
        record = (await forge.store.load(forge.scope)).records["add_numbers"]
        assert [e.status for e in record.entries] == [
            VersionStatus.DEPRECATED,
            VersionStatus.ACTIVE,
        ]
        assert record.entries[1].version.parent_hash == record.entries[0].version.hash

    async def test_update_inherits_unchanged_fields(self, forge):
        await forge.handle(add_spec())
        await forge.handle(
            {
                "op": "update",
                "name": "add_numbers",
                "description": "Adds two integers, exactly.",
            }
        )
        v = await active(forge)
        assert v.number == 2 and v.code == ADD_CODE and len(v.tests) == 1

    async def test_failed_update_keeps_the_working_version(self, forge):
        await forge.handle(add_spec())
        result = await forge.handle(
            {
                "op": "update",
                "name": "add_numbers",
                "code": "def run(args, ctx):\n    return {'context': 'broken'}\n",
            }
        )
        assert not result["ok"]
        assert (await active(forge)).number == 1
        record = (await forge.store.load(forge.scope)).records["add_numbers"]
        assert record.entries[1].status is VersionStatus.REJECTED

    async def test_identical_update_is_refused_not_bumped(self, forge):
        await forge.handle(add_spec())
        result = await forge.handle(
            {"op": "update", "name": "add_numbers", "code": ADD_CODE}
        )
        assert (
            result["error"]["code"] == "invalid_request"
            and "already has exactly this content" in result["error"]["message"]
        )
        assert (await active(forge)).number == 1

    async def test_update_to_an_old_content_points_at_rollback(self, forge):
        await forge.handle(add_spec())
        await forge.handle(
            {
                "op": "update",
                "name": "add_numbers",
                "code": V2_CODE,
                "args_schema": V2_SCHEMA,
            }
        )
        result = await forge.handle(
            {
                "op": "update",
                "name": "add_numbers",
                "code": ADD_CODE,
                "args_schema": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                },
            }
        )
        assert "rollback" in result["error"]["hint"]

    async def test_update_needs_a_change_and_an_existing_tool(self, forge):
        await forge.handle(add_spec())
        assert (
            "nothing to change"
            in (await forge.handle({"op": "update", "name": "add_numbers"}))["error"][
                "message"
            ]
        )
        assert (
            await forge.handle({"op": "update", "name": "ghost_tool", "code": ADD_CODE})
        )["error"]["code"] == "tool_not_found"

    async def test_update_of_a_deleted_tool_points_to_rollback(self, forge):
        await forge.handle(add_spec())
        await forge.handle({"op": "delete", "name": "add_numbers"})
        result = await forge.handle(
            {"op": "update", "name": "add_numbers", "code": V2_CODE}
        )
        assert (
            result["error"]["code"] == "tool_not_found"
            and "rollback" in result["error"]["hint"]
        )


class TestDeleteRollbackTest:
    async def test_delete_is_soft_and_rollback_restores(self, forge):
        await forge.handle(add_spec())
        deleted = await forge.handle(
            {"op": "delete", "name": "add_numbers", "reason": "not needed"}
        )
        assert deleted["ok"] and await active(forge) is None
        assert (await forge.handle({"op": "list"}))["count"] == 0
        assert (await forge.handle({"op": "list", "include_deleted": True}))["tools"][
            0
        ]["state"] == "deleted"
        restored = await forge.handle(
            {"op": "rollback", "name": "add_numbers", "version": 1}
        )
        assert restored["ok"] and (await active(forge)).number == 1

    async def test_delete_twice(self, forge):
        await forge.handle(add_spec())
        await forge.handle({"op": "delete", "name": "add_numbers"})
        assert (await forge.handle({"op": "delete", "name": "add_numbers"}))["error"][
            "code"
        ] == "tool_not_found"

    async def test_rollback_to_the_previous_version(self, forge):
        await forge.handle(add_spec())
        await forge.handle(
            {
                "op": "update",
                "name": "add_numbers",
                "code": V2_CODE,
                "args_schema": V2_SCHEMA,
            }
        )
        result = await forge.handle({"op": "rollback", "name": "add_numbers"})
        assert (
            result["ok"] and result["tool"]["version"] == 1 and result["replaced"] == 2
        )
        record = (await forge.store.load(forge.scope)).records["add_numbers"]
        assert [e.status for e in record.entries] == [
            VersionStatus.ACTIVE,
            VersionStatus.DEPRECATED,
        ]

    async def test_rollback_errors(self, forge):
        await forge.handle(add_spec())
        assert (
            "no earlier version"
            in (await forge.handle({"op": "rollback", "name": "add_numbers"}))["error"][
                "message"
            ]
        )
        assert (
            "already active"
            in (
                await forge.handle(
                    {"op": "rollback", "name": "add_numbers", "version": 1}
                )
            )["error"]["message"]
        )
        assert (
            await forge.handle({"op": "rollback", "name": "add_numbers", "version": 9})
        )["error"]["code"] == "version_not_found"
        await forge.handle(
            add_spec(
                name="other_tool",
                tests=[
                    {"name": "w", "args": {"a": 1, "b": 2}, "expect": {"context": "9"}}
                ],
            )
        )
        result = await forge.handle(
            {"op": "rollback", "name": "other_tool", "version": 1}
        )
        assert "never passed the gate" in result["error"]["message"]

    async def test_rollback_is_gated_again(self, forge):
        await forge.handle(add_spec())
        await forge.handle(
            {
                "op": "update",
                "name": "add_numbers",
                "code": V2_CODE,
                "args_schema": V2_SCHEMA,
            }
        )

        class PolicyTightened(Gate):
            async def evaluate(self, version):
                return GateReport(
                    False, "policy", (Violation("policy_changed", "no longer allowed"),)
                )

        forge.gate = PolicyTightened()  # the rules changed since v1 was accepted
        result = await forge.handle(
            {"op": "rollback", "name": "add_numbers", "version": 1}
        )
        assert result["error"]["code"] == "gate_rejected"
        assert result["error"]["violations"][0]["rule"] == "policy_changed"
        assert (await active(forge)).number == 2  # unchanged

    async def test_test_op_reruns_declared_tests(self, forge):
        await forge.handle(add_spec())
        result = await forge.handle({"op": "test", "name": "add_numbers"})
        assert (
            result["ok"] and result["passed"] and result["tests"][0]["name"] == "adds"
        )
        log = await forge.store.read_log(forge.scope)
        assert "tool_tested" in [e.type for e in log]


class TestReadList:
    async def test_read_shows_code_schema_tests_and_history(self, forge):
        await forge.handle(add_spec())
        await forge.handle(
            {
                "op": "update",
                "name": "add_numbers",
                "code": V2_CODE,
                "args_schema": V2_SCHEMA,
            }
        )
        result = await forge.handle({"op": "read", "name": "add_numbers"})
        tool = result["tool"]
        assert (
            tool["version"] == 2
            and tool["status"] == "active"
            and "total" in tool["code"]
        )
        assert tool["args_schema"] == V2_SCHEMA and tool["tests"][0]["name"] == "adds"
        assert [(h["version"], h["status"]) for h in result["history"]] == [
            (1, "deprecated"),
            (2, "active"),
        ]
        old = await forge.handle({"op": "read", "name": "add_numbers", "version": 1})
        assert old["tool"]["version"] == 1 and old["tool"]["status"] == "deprecated"

    async def test_read_unknown(self, forge):
        result = await forge.handle({"op": "read", "name": "ghost_tool"})
        assert (
            result["error"]["code"] == "tool_not_found"
            and "list" in result["error"]["hint"]
        )

    async def test_list_filters_and_sorts(self, forge):
        await forge.handle(add_spec(name="zeta_tool"))
        await forge.handle(add_spec(name="alpha_tool", description="Greets people."))
        names = [t["name"] for t in (await forge.handle({"op": "list"}))["tools"]]
        assert names == ["alpha_tool", "zeta_tool"]
        found = (await forge.handle({"op": "list", "query": "greet"}))["tools"]
        assert [t["name"] for t in found] == ["alpha_tool"]
        row = found[0]
        assert (
            row["state"] == "active" and row["scope"] == "user" and row["version"] == 1
        )

    async def test_list_shows_inactive_tools_that_never_passed(self, forge):
        await forge.handle(
            add_spec(
                tests=[
                    {"name": "w", "args": {"a": 1, "b": 2}, "expect": {"context": "0"}}
                ]
            )
        )
        row = (await forge.handle({"op": "list"}))["tools"][0]
        assert row["state"] == "inactive"


class TestScopesAndModes:
    async def test_tenant_tools_are_visible_but_read_only(self, services, forge, clock):
        tenant_belt = services.toolbelt(
            __import__("types").SimpleNamespace(
                tenant_id="tenant-a", user_id=None, run_id="r"
            )
        )
        tenant_forge = tenant_belt.forge_tool.forge
        refused = await tenant_forge.handle(add_spec(name="shared_tool"))
        assert refused["error"]["code"] == "not_permitted"
        # An admin path (phase 2) would write tenant tools; simulate through the store.
        from control_plane.agent.adaptive.domain.events import Event, ToolVersionEvent
        from control_plane.agent.adaptive.domain.tool import ToolTest, ToolVersion

        v = ToolVersion.build(
            name="shared_tool",
            number=1,
            description="Shared.",
            code=ADD_CODE,
            args_schema={
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            },
            tests=[ToolTest.build("t", {"a": 1, "b": 1}, {"context": "2"})],
        )
        events = [
            Event(
                f"e{i}",
                ToolVersionEvent(
                    "shared_tool",
                    1,
                    v.hash,
                    s,
                    content=v.to_dict() if s == "draft" else None,
                ),
            )
            for i, s in enumerate(["draft", "tested", "active"])
        ]
        await services.store.append(Scope("tenant-a"), events, actor=Actor())
        listed = (await forge.handle({"op": "list"}))["tools"]
        assert listed[0]["name"] == "shared_tool" and listed[0]["scope"] == "tenant"
        assert (await forge.handle({"op": "read", "name": "shared_tool"}))["tool"][
            "scope"
        ] == "tenant"
        assert (await forge.handle(add_spec(name="shared_tool")))["error"][
            "code"
        ] == "already_exists"
        assert (
            await forge.handle({"op": "update", "name": "shared_tool", "code": V2_CODE})
        )["error"]["code"] == "not_permitted"
        # another tenant sees nothing
        other = services.toolbelt(
            __import__("types").SimpleNamespace(
                tenant_id="tenant-b", user_id="user-1", run_id="r"
            )
        ).forge_tool.forge
        assert (await other.handle({"op": "list"}))["count"] == 0

    async def test_users_do_not_see_each_others_tools(self, services, forge):
        await forge.handle(add_spec())
        other = services.toolbelt(
            __import__("types").SimpleNamespace(
                tenant_id="tenant-a", user_id="user-2", run_id="r"
            )
        ).forge_tool.forge
        assert (await other.handle({"op": "list"}))["count"] == 0

    async def test_read_only_forge_refuses_writes_but_discovers(
        self, services, context
    ):
        services.writes = False
        forge = services.toolbelt(context).forge_tool.forge
        for op in ("create", "update", "delete", "rollback"):
            result = await forge.handle({"op": op, "name": "abc_tool"})
            assert (
                result["error"]["code"] == "not_permitted"
                and "list" in result["error"]["hint"]
            )
        assert (await forge.handle({"op": "list"}))["ok"]

    async def test_concurrent_change_is_a_clear_conflict(self, forge):
        # Another writer lands between this create's load and its append.
        original = forge.store.append

        async def racing(scope, events, **kw):
            forge.store.append = original
            await forge.handle(add_spec(name="other_tool"))
            return await original(scope, events, **kw)

        forge.store.append = racing
        result = await forge.handle(add_spec())
        assert (
            result["error"]["code"] == "conflict"
            and "read it again" in result["error"]["hint"]
        )

    async def test_store_failure_becomes_internal_error_not_a_crash(
        self, services, context
    ):
        services.store = FaultyStore(services.store, lambda events: True)
        forge = services.toolbelt(context).forge_tool.forge
        result = await forge.handle(add_spec())
        assert result["error"]["code"] == "internal_error"
        assert (await forge.store.load(forge.scope)).catalog_version == 0

    async def test_failed_append_leaves_nothing_active(self, services, context):
        services.store = FaultyStore(services.store, lambda events: len(events) > 1)
        forge = services.toolbelt(context).forge_tool.forge
        await forge.handle(add_spec())
        assert (await forge.store.load(forge.scope)).records == {}
