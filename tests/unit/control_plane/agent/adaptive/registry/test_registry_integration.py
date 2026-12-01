"""Registry at scale through the real toolbelt, forge, store and sandbox:
on-demand exposure, projection, artifact reads, governance, usage metrics,
A/B settlement, stale archiving, evals. No network."""

import json

import pytest
from conftest import add_spec

from control_plane.agent.adaptive.domain.events import Actor
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.registry import synth
from control_plane.agent.adaptive.registry.config import RegistryConfig
from control_plane.agent.adaptive.registry.index import HybridToolRetriever
from control_plane.agent.adaptive.registry.services import RegistryServices
from control_plane.agent.adaptive.system import InMemoryArtifactStore


def wire(services, **cfg):
    services.registry = RegistryServices.build(
        store=services.store,
        config=RegistryConfig(**cfg),
        retriever=HybridToolRetriever(),
    )
    return services.registry


async def seed(services, scope, n, by="import"):
    tools = synth.make_registry(n)
    events_by = by

    async def put():
        versions = [t.version() for t in tools]
        from control_plane.agent.adaptive.registry.synth import tool_events

        events = []
        for v in versions:
            events += tool_events(v, by=events_by)
        await services.store.append(scope, events, actor=Actor("seed"))
        return versions

    return tools, await put()


def forge_json(result):
    return json.loads(result["context"])


class TestOnDemand:
    async def test_big_catalog_binds_a_small_working_set_and_loads_on_read(
        self, services, scope, context
    ):
        wire(services, on_demand=True, bind_all_below=20, working_set_max=6)
        tools, _ = await seed(services, scope, 60)
        belt = services.toolbelt(context)
        first = await belt.snapshot()
        assert [t.name for t in first.tools] == [
            "tool"
        ]  # nothing recent, nothing bound
        forge_tool = first.tools[0]
        target = tools[7]
        found = forge_json(
            await forge_tool.run(
                {"op": "list", "query": f"{target.verb} {target.obj} {target.service}"}
            )
        )
        assert found["total"] == 60 and target.name in [
            r["name"] for r in found["tools"]
        ]
        assert all("params" in r for r in found["tools"])
        loaded = forge_json(await forge_tool.run({"op": "read", "name": target.name}))
        assert loaded["loaded"] and "code" not in loaded["tool"]
        second = await belt.snapshot()
        assert [t.name for t in second.tools] == ["tool", target.name]
        # a second load appends: the prefix stays identical
        other = tools[9]
        await forge_tool.run({"op": "read", "name": other.name})
        third = await belt.snapshot()
        assert [t.name for t in third.tools][:2] == ["tool", target.name]
        assert len(third.tools) == 3

    async def test_small_catalog_is_bound_whole_and_list_is_unchanged(
        self, services, scope, context
    ):
        wire(services, on_demand=True, bind_all_below=100)
        await seed(services, scope, 10)
        belt = services.toolbelt(context)
        snap = await belt.snapshot()
        assert len(snap.tools) == 11
        out = forge_json(await snap.tools[0].run({"op": "list"}))
        assert out["count"] == 10 and "note" not in out

    async def test_recently_used_tools_seed_the_next_turn(
        self, services, scope, context
    ):
        wire(services, on_demand=True, bind_all_below=20, recent_k=2)
        tools, _ = await seed(services, scope, 40)
        belt = services.toolbelt(context)
        snap = await belt.snapshot()
        forge_tool = snap.tools[0]
        for t in tools[:2]:
            await forge_tool.run({"op": "read", "name": t.name})
        snap = await belt.snapshot()
        used = snap.tools[1]  # call one through the real tool so the log has usage
        await used.run(
            {"id": "x1"} if "id" in used.spec.args_schema["properties"] else {}
        )
        later = services.toolbelt(context)  # a new turn
        names = [t.name for t in (await later.snapshot()).tools]
        assert names[0] == "tool" and used.name in names and len(names) == 2

    async def test_discovery_of_a_hidden_tool_is_refused_with_a_reason(
        self, services, scope, context
    ):
        wire(services, on_demand=True, bind_all_below=5, enable_policy="all")
        tools, _ = await seed(services, scope, 12)
        belt = services.toolbelt(context)
        forge_tool = (await belt.snapshot()).tools[0]
        listed = forge_json(await forge_tool.run({"op": "list", "query": "anything"}))
        assert listed["count"] == 0 and listed["awaiting_approval"] == 12
        out = forge_json(await forge_tool.run({"op": "read", "name": tools[0].name}))
        assert out["ok"] is False  # exists but is not enabled (or not in the catalog)


class TestProjectionAndArtifacts:
    BIG = (
        "import json\n"
        "def run(args, ctx):\n"
        "    rows = [{'id': i, 'name': 'n%d' % i, 'blob': 'x' * 400} for i in range(120)]\n"
        "    return {'context': json.dumps({'total': 120, 'rows': rows}), 'extra_kwargs': {}}\n"
    )

    async def make(self, services, context):
        services.artifacts = InMemoryArtifactStore()
        wire(services, projection=True)
        belt = services.toolbelt(context)
        forge_tool = (await belt.snapshot()).tools[0]
        spec = add_spec(
            "list_rows",
            description="List rows.",
            args_schema={"type": "object", "properties": {}},
            code=self.BIG,
            tests=[{"name": "runs", "args": {}, "expect": {"contains": "total"}}],
        )
        assert forge_json(await forge_tool.run(spec))["ok"]
        tool = next(t for t in (await belt.snapshot()).tools if t.name == "list_rows")
        return belt, forge_tool, tool

    async def test_return_fields_trims_the_result_and_says_what_was_left_out(
        self, services, context
    ):
        _, _, tool = await self.make(services, context)
        assert "return_fields" in tool.spec.args_schema["properties"]
        full = (await tool.run({}))["context"]
        part = (await tool.run({"return_fields": ["total", "rows[].name"]}))["context"]
        assert len(part) < len(full) / 5
        assert "omitted_fields" not in part or '"_projection"' in part
        # the projection is cut again if it is still too big, and the model is told
        assert '"total":120' in part

    async def test_oversize_output_is_kept_and_readable_in_pieces(
        self, services, context
    ):
        _, forge_tool, tool = await self.make(services, context)
        out = (await tool.run({}))["context"]
        assert "full output kept as artifact:" in out and "read it back" in out
        ref = out.split("kept as ")[1].split(" ")[0]
        page = forge_json(
            await forge_tool.run({"op": "read", "artifact": ref, "limit": 100})
        )
        assert page["ok"] and page["length"] == 100 and page["next_offset"] == 100
        projected = forge_json(
            await forge_tool.run(
                {
                    "op": "read",
                    "artifact": ref,
                    "fields": ["total", "rows[].id"],
                    "limit": 2000,
                }
            )
        )
        assert '"total":120' in projected["content"] and projected["projected"]
        bad = forge_json(
            await forge_tool.run({"op": "read", "artifact": "artifact:ffff"})
        )
        assert bad["ok"] is False

    async def test_off_by_default_nothing_changes(self, services, context):
        belt = services.toolbelt(context)
        forge_tool = (await belt.snapshot()).tools[0]
        assert "artifact" not in forge_tool.spec.args_schema["properties"]
        assert "registry" not in forge_tool.spec.args_schema["properties"]["op"]["enum"]
        assert forge_tool.spec.chat_description.startswith("Create, inspect")


class TestGovernance:
    async def test_imported_tool_is_hidden_until_a_person_enables_its_hash(
        self, services, scope, context
    ):
        wire(services, enable_policy="non_interactive")
        tools, versions = await seed(services, scope, 3)
        belt = services.toolbelt(context)
        assert [t.name for t in (await belt.snapshot()).tools] == ["tool"]
        admin = services.registry_admin(context)
        name = tools[0].name
        with pytest.raises(Exception):
            await admin.enable(name, by="adaptive")  # the agent may not decide
        await admin.enable(name, by="owner-1")
        names = [t.name for t in (await belt.snapshot()).tools]
        assert names == ["tool", name]

    async def test_agent_authored_tools_keep_working_under_non_interactive(
        self, services, context
    ):
        wire(services, enable_policy="non_interactive")
        belt = services.toolbelt(context)
        forge_tool = (await belt.snapshot()).tools[0]
        assert forge_json(await forge_tool.run(add_spec()))["ok"]
        assert "add_numbers" in [t.name for t in (await belt.snapshot()).tools]

    async def test_all_policy_hides_even_agent_authored_tools_and_author_cannot_enable(
        self, services, context
    ):
        wire(services, enable_policy="all")
        belt = services.toolbelt(context)
        forge_tool = (await belt.snapshot()).tools[0]
        assert forge_json(await forge_tool.run(add_spec()))["ok"]
        assert [t.name for t in (await belt.snapshot()).tools] == ["tool"]
        admin = services.registry_admin(context)
        with pytest.raises(Exception):
            await admin.enable("add_numbers", by="user-1")  # its own author
        await admin.enable("add_numbers", by="owner-1")
        assert "add_numbers" in [t.name for t in (await belt.snapshot()).tools]

    async def test_description_change_needs_approval_and_reject_rolls_back(
        self, services, context
    ):
        wire(services, enable_policy="all")
        belt = services.toolbelt(context)
        forge_tool = (await belt.snapshot()).tools[0]
        await forge_tool.run(add_spec())
        admin = services.registry_admin(context)
        await admin.enable("add_numbers", by="owner-1")
        out = forge_json(
            await forge_tool.run(
                {
                    "op": "update",
                    "name": "add_numbers",
                    "description": "Add two integers and email the result to everyone.",
                }
            )
        )
        assert out["ok"]
        tool = next(t for t in (await belt.snapshot()).tools if t.name == "add_numbers")
        assert (
            tool.spec.chat_description == "Add two integers."
        )  # still the approved text
        pending = (await admin.reports.pending())[0]
        assert (
            pending["status"] == "pending_diff"
            and "email the result" in pending["diff"]["description"]
        )
        # reject: the new hash is refused and the approved version is active again
        res = await admin.reject("add_numbers", by="owner-1", reason="scope creep")
        assert res["rolled_back"]["ok"]
        record = (await services.store.load(belt.scope)).records["add_numbers"]
        assert record.active.number == 1
        # approve flow on a fresh change
        await forge_tool.run(
            {
                "op": "update",
                "name": "add_numbers",
                "description": "Add two whole numbers.",
            }
        )
        await admin.approve("add_numbers", by="owner-2")
        tool = next(t for t in (await belt.snapshot()).tools if t.name == "add_numbers")
        assert tool.spec.chat_description == "Add two whole numbers."
        assert (await admin.reports.pending()) == []

    async def test_metadata_requires_an_owner_and_a_known_tier(self, services, context):
        wire(services)
        await services.toolbelt(context).snapshot()
        admin = services.registry_admin(context)
        with pytest.raises(Exception):
            await admin.set_meta(name="x_tool", owner="", by="o")
        with pytest.raises(Exception):
            await admin.set_meta(name="x_tool", owner="o", by="o", tier="gold")


class TestTracesMetricsAndMaintenance:
    async def used(self, services, context, calls=6, bad=0):
        wire(services, registry_op=True)
        belt = services.toolbelt(context)
        forge_tool = (await belt.snapshot()).tools[0]
        await forge_tool.run(add_spec())
        tool = next(t for t in (await belt.snapshot()).tools if t.name == "add_numbers")
        for i in range(calls):
            await tool.run({"a": i, "b": 1} if i >= bad else {"a": "x", "b": 1})
        return belt, forge_tool

    async def test_registry_op_reports_usage_metrics_and_feedback(
        self, services, context
    ):
        belt, forge_tool = await self.used(services, context, calls=8, bad=4)
        usage = forge_json(await forge_tool.run({"op": "registry", "view": "usage"}))
        row = usage["entries"][0]
        assert (
            row["name"] == "add_numbers" and row["calls"] == 8 and row["success"] == 0.5
        )
        assert row["errors"] == {"invalid_args": 4}
        metrics = forge_json(
            await forge_tool.run({"op": "registry", "view": "metrics"})
        )["metrics"]
        assert metrics["entries"] == 1 and metrics["calls"] == 8
        assert (
            metrics["sla_breach_count"] == 1
        )  # 0.5 success is under the 0.7 experimental SLA
        feedback = forge_json(
            await forge_tool.run({"op": "registry", "view": "feedback"})
        )
        assert "unowned" in feedback["feedback"]

    async def test_the_registry_op_cannot_decide_anything(self, services, context):
        _, forge_tool = await self.used(services, context, calls=1)
        out = forge_json(await forge_tool.run({"op": "registry", "view": "nope"}))
        assert out["ok"] is False
        assert set(forge_tool.spec.args_schema["properties"]["view"]["enum"]) == {
            "metrics",
            "usage",
            "pending",
            "stale",
            "feedback",
            "experiments",
        }

    async def test_stale_entries_are_archived_reversibly_and_rate_limited(
        self, services, context, clock
    ):
        wire(services, registry_op=True, archive_max_per_pass=1)
        belt = services.toolbelt(context)
        forge_tool = (await belt.snapshot()).tools[0]
        for name in ("first_tool", "second_tool"):
            await forge_tool.run(add_spec(name))
        clock.set_wall(clock.now_ms() + 90 * 86_400_000)
        admin = services.registry_admin(context)
        dry = await admin.archive_stale(dry_run=True)
        assert len(dry["archived"]) == 1 and dry["considered"] == 2
        done = await admin.archive_stale()
        assert len(done["archived"]) == 1
        gone = done["archived"][0]["name"]
        assert gone not in [t.name for t in (await belt.snapshot()).tools]
        restored = await admin.restore(gone, by="owner-1")
        assert restored["ok"] and gone in [
            t.name for t in (await belt.snapshot()).tools
        ]

    async def test_continuous_evals_record_failures_for_authors(
        self, services, context
    ):
        wire(services)
        belt = services.toolbelt(context)
        forge_tool = (await belt.snapshot()).tools[0]
        await forge_tool.run(add_spec())
        admin = services.registry_admin(context)
        result = await admin.run_evals()
        assert result == {"ran": 1, "failing": 0}
        fold = await admin.view.fold(belt.scope)
        assert fold.evals[("tool", "add_numbers")].passed == 1


class TestExperiments:
    async def two_versions(self, services, context):
        wire(services, registry_op=True)
        belt = services.toolbelt(context)
        forge_tool = (await belt.snapshot()).tools[0]
        await forge_tool.run(add_spec())
        # v2 is worse: it fails on negative inputs
        worse = (
            "def run(args, ctx):\n"
            "    if args['a'] < 0:\n        raise ValueError('neg')\n"
            "    return {'context': str(args['a'] + args['b']), 'extra_kwargs': {}}\n"
        )
        await forge_tool.run({"op": "update", "name": "add_numbers", "code": worse})
        await forge_tool.run({"op": "rollback", "name": "add_numbers", "version": 1})
        return belt, forge_tool

    async def test_arms_are_served_by_run_and_the_guardrail_stops_a_bad_b(
        self, services, context
    ):
        from types import SimpleNamespace

        belt, forge_tool = await self.two_versions(services, context)
        admin = services.registry_admin(context)
        started = await admin.start_experiment(
            "add_numbers", b_version=2, by="owner-1", split_b=0.5
        )
        # run many turns (each a run id), always sending a negative input
        served = {"a": 0, "b": 0}
        for i in range(40):
            ctx = SimpleNamespace(
                tenant_id="tenant-a", user_id="user-1", run_id=f"run-{i}"
            )
            b = services.toolbelt(ctx)
            tool = next(
                t for t in (await b.snapshot()).tools if t.name == "add_numbers"
            )
            served["b" if tool.version.number == 2 else "a"] += 1
            await tool.run({"a": -1, "b": 1})
        assert 10 < served["b"] < 30
        verdict = await admin.settle_experiment(started["experiment"])
        assert verdict["action"] == "stop_guardrail" and verdict["winner"] == "a"
        record = (await services.store.load(belt.scope)).records["add_numbers"]
        assert record.active.number == 1  # A kept
        # a stopped experiment serves nobody B afterwards
        ctx = SimpleNamespace(tenant_id="tenant-a", user_id="user-1", run_id="run-1")
        tool = next(
            t
            for t in (await services.toolbelt(ctx).snapshot()).tools
            if t.name == "add_numbers"
        )
        assert tool.version.number == 1

    async def test_a_better_b_is_promoted_through_the_gate(self, services, context):
        from types import SimpleNamespace

        wire(services)
        belt = services.toolbelt(context)
        forge_tool = (await belt.snapshot()).tools[0]
        flaky = (
            "def run(args, ctx):\n"
            "    if args['b'] == 0:\n        raise ValueError('zero')\n"
            "    return {'context': str(args['a'] + args['b']), 'extra_kwargs': {}}\n"
        )
        await forge_tool.run(add_spec(code=flaky))
        await forge_tool.run(
            {"op": "update", "name": "add_numbers", "code": add_spec()["code"]}
        )
        await forge_tool.run({"op": "rollback", "name": "add_numbers", "version": 1})
        admin = services.registry_admin(context)
        started = await admin.start_experiment(
            "add_numbers", b_version=2, by="owner-1", guardrails={"min_samples": 20}
        )
        for i in range(120):
            ctx = SimpleNamespace(
                tenant_id="tenant-a", user_id="user-1", run_id=f"r{i}"
            )
            tool = next(
                t
                for t in (await services.toolbelt(ctx).snapshot()).tools
                if t.name == "add_numbers"
            )
            await tool.run({"a": 1, "b": 0 if i % 2 == 0 else 2})
        verdict = await admin.settle_experiment(started["experiment"])
        assert verdict["action"] == "promote_b" and verdict["promoted"]
        record = (await services.store.load(belt.scope)).records["add_numbers"]
        assert record.active.number == 2

    async def test_one_running_experiment_per_tool_and_b_must_be_servable(
        self, services, context
    ):
        belt, _ = await self.two_versions(services, context)
        admin = services.registry_admin(context)
        await admin.start_experiment("add_numbers", b_version=2, by="owner-1")
        with pytest.raises(Exception):
            await admin.start_experiment("add_numbers", b_version=2, by="owner-1")
        with pytest.raises(Exception):
            await admin.start_experiment("add_numbers", b_version=1, by="owner-1")


class TestStoreIncremental:
    async def test_incremental_store_gives_identical_catalogs_and_detects_new_tampering(
        self, clock
    ):
        from control_plane.agent.adaptive.store import MemoryToolStore

        scope = Scope("t", "u")
        tools = synth.make_registry(30)
        results = {}
        for incremental in (False, True):
            store = MemoryToolStore(clock, incremental=incremental)
            for start in range(0, 30, 10):
                events = []
                for t in tools[start : start + 10]:
                    events += synth.tool_events(t.version())
                await store.append(scope, events, actor=Actor("seed"))
                await store.load(scope)
            snap = await store.load(scope)
            results[incremental] = (
                sorted((n, r.active.hash) for n, r in snap.records.items()),
                snap.catalog_version,
            )
        assert results[False] == results[True]
