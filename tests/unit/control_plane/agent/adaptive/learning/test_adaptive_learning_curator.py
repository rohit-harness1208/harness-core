"""The curator keeps a scope's catalog small: a model proposes creates, updates and deletes,
code enforces the rules, and every change goes through the forge's gate."""

import json

import pytest
from adaptive_learning_support import SCOPE, write_run

from control_plane.agent.adaptive.learning.curator import Curator
from control_plane.agent.adaptive.learning.testing import ScriptedLearner

SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
}


def spec(name, suffix="", code=None):
    return {
        "op": "create",
        "name": name,
        "description": f"Upper-case the text{suffix}.",
        "args_schema": SCHEMA,
        "code": code
        or f"def run(args, ctx):\n    return {{'context': args['text'].upper() + '{suffix}', 'extra_kwargs': {{}}}}\n",
        "tests": [{"name": "up", "args": {"text": "hi"}, "expect": {"contains": "HI"}}],
    }


async def catalog(forge, *names):
    for name in names:
        result = await forge.handle(spec(name, suffix=name[:1]))
        assert result["ok"], result


def op(kind, name, **fields):
    base = {
        "op": kind,
        "name": name,
        "replaced_by": "",
        "reason": "test",
        "description": "",
        "code": "",
        "args_schema_json": "",
        "tests_json": "",
        "capabilities": [],
    }
    return {**base, **fields}


def plan(*ops):
    return ScriptedLearner({"curate": {"ops": list(ops), "note": "n"}})


def curator(services, forge, model, **kw):
    return Curator(
        store=services.store, model=model, forge_for=lambda scope: forge, **kw
    )


async def active(services):
    snapshot = await services.store.load(SCOPE)
    return {n for n, r in snapshot.records.items() if r.active}


@pytest.mark.asyncio
async def test_a_duplicate_is_replaced_by_a_better_tool_and_deleted(services, forge):
    await catalog(forge, "shout", "yell", "whisper", "murmur")
    better = spec("shout")
    model = plan(
        op(
            "update",
            "shout",
            description="Upper-case any text, with an optional suffix.",
            code=better["code"],
            tests_json=json.dumps(better["tests"]),
        ),
        op("delete", "yell", replaced_by="shout"),
    )
    report = await curator(services, forge, model).run(SCOPE)
    assert [(o.op, o.name, o.status) for o in report.outcomes] == [
        ("update", "shout", "ok"),
        ("delete", "yell", "ok"),
    ]
    assert await active(services) == {"shout", "whisper", "murmur"}
    record = (await services.store.load(SCOPE)).records["shout"]
    assert (
        record.active.number == 2 and "Upper-case any text" in record.active.description
    )


@pytest.mark.asyncio
async def test_a_delete_needs_an_active_replacement(services, forge):
    await catalog(forge, "shout", "yell", "whisper", "murmur")
    model = plan(op("delete", "yell", replaced_by="ghost"))
    report = await curator(services, forge, model).run(SCOPE)
    assert report.outcomes[0].status == "skipped"
    assert "yell" in await active(services)


@pytest.mark.asyncio
async def test_a_used_tool_is_kept_unless_replaced_and_a_never_used_one_may_go(
    services, forge
):
    await catalog(forge, "shout", "yell", "whisper", "murmur")
    await write_run(
        services.store, "r1", "q", [("c1", "whisper", {"text": "a"}, "A", True)]
    )
    model = plan(op("delete", "whisper"), op("delete", "murmur"))
    report = await curator(services, forge, model).run(SCOPE)
    by_name = {o.name: o.status for o in report.outcomes}
    assert by_name == {"whisper": "skipped", "murmur": "ok"}
    assert await active(services) == {"shout", "yell", "whisper"}


@pytest.mark.asyncio
async def test_a_replacement_the_gate_refuses_blocks_the_delete(services, forge):
    await catalog(forge, "shout", "yell", "whisper", "murmur")
    broken = spec("canon", code="import socket\n\ndef run(args, ctx):\n    return {}\n")
    model = plan(
        op(
            "create",
            "canon",
            description=broken["description"],
            code=broken["code"],
            args_schema_json=json.dumps(SCHEMA),
            tests_json=json.dumps(broken["tests"]),
        ),
        op("delete", "yell", replaced_by="canon"),
    )
    report = await curator(services, forge, model).run(SCOPE)
    assert [o.status for o in report.outcomes] == ["rejected", "skipped"]
    assert await active(services) == {"shout", "yell", "whisper", "murmur"}


@pytest.mark.asyncio
async def test_a_small_catalog_is_left_alone_without_a_model_call(services, forge):
    await catalog(forge, "shout", "yell")
    model = plan(op("delete", "yell", replaced_by="shout"))
    report = await curator(services, forge, model, min_tools=4).run(SCOPE)
    assert report.skipped and not report.outcomes and model.calls == []


@pytest.mark.asyncio
async def test_the_plan_is_capped_and_deletes_come_last(services, forge):
    await catalog(forge, "shout", "yell", "whisper", "murmur")
    better = spec("shout")
    model = plan(
        op("delete", "yell", replaced_by="shout"),
        op("delete", "whisper", replaced_by="shout"),
        op(
            "update",
            "shout",
            code=better["code"],
            tests_json=json.dumps(better["tests"]),
        ),
    )
    report = await curator(services, forge, model, max_ops=2).run(SCOPE)
    assert [o.op for o in report.outcomes] == ["update", "delete"]
    assert await active(services) == {"shout", "whisper", "murmur"}


@pytest.mark.asyncio
async def test_changes_are_marked_as_the_curators_and_can_be_rolled_back(
    services, forge
):
    await catalog(forge, "shout", "yell", "whisper", "murmur")
    model = plan(op("delete", "yell", replaced_by="shout", reason="duplicate of shout"))
    await curator(services, forge, model).run(SCOPE)
    entries = (await services.store.load(SCOPE)).records["yell"].entries
    assert any("curator: duplicate of shout" in e.reason for e in entries)
    result = await forge.handle({"op": "rollback", "name": "yell"})
    assert result["ok"] and "yell" in await active(services)


@pytest.mark.asyncio
async def test_a_replacement_that_does_not_accept_the_same_arguments_is_refused(
    services, forge
):
    other = spec("pairs")
    other["args_schema"] = {
        "type": "object",
        "properties": {"left": {"type": "string"}, "right": {"type": "string"}},
        "required": ["left", "right"],
    }
    other["code"] = (
        "def run(args, ctx):\n    return {'context': args['left'] + args['right'], 'extra_kwargs': {}}\n"
    )
    other["tests"] = [
        {"name": "p", "args": {"left": "a", "right": "b"}, "expect": {"contains": "ab"}}
    ]
    await catalog(forge, "shout", "yell", "whisper")
    assert (await forge.handle(other))["ok"]
    model = plan(
        op(
            "delete", "yell", replaced_by="pairs"
        ),  # no `text` argument, new required ones
        op("delete", "whisper", replaced_by="shout"),  # same shape: allowed
    )
    report = await curator(services, forge, model).run(SCOPE)
    by_name = {o.name: o for o in report.outcomes}
    assert (
        by_name["yell"].status == "skipped" and "no argument" in by_name["yell"].detail
    )
    assert by_name["whisper"].status == "ok"
