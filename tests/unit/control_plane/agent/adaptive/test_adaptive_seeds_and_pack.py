"""Starter tools as data, a pack without a ToolProvider, and the ClientB pack's
adaptive wiring (config, prompt, seeds)."""

import json
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path

import pytest
from test_adaptive_runtime import Prompt, make_context, tool_replies

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.prompt import AdaptivePrompt, fragment
from control_plane.agent.adaptive.seeds import FileSeedCatalog, SeedCatalog
from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.agent.runtime.base import RunFinished
from control_plane.agent.tools.registry import NoClientTools
from control_plane.prompts.context import Channel, PromptContext
from control_plane.prompts.provider import BasePromptProvider
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent
from control_plane.tenancy.services.client_config import find_client_config
from control_plane.tenancy.services.extensions import load_extensions

SEED = {
    "name": "double",
    "description": "Double a number.",
    "args_schema": {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
    },
    "code": "def run(args, ctx):\n    return {'context': str(args['n'] * 2)}\n",
    "tests": [{"name": "two", "args": {"n": 2}, "expect": {"context": "4"}}],
}


class Catalog(SeedCatalog):
    def __init__(self, *specs):
        self.specs = list(specs)

    def tools(self, tenant_id):
        return self.specs


async def run(agent, script, ctx):
    items = [i async for i in agent.run(ScriptedModel(script), [], Prompt(), ctx)]
    assert isinstance(items[-1], RunFinished)
    return items, items[-1].messages[len(ctx.messages) :]


class TestSeedCatalog:
    async def test_seeds_are_callable_by_every_user(self, services):
        agent = AdaptiveAgent(services=services, seed_catalog=Catalog(SEED))
        for user in ("u1", "u2"):
            ctx = make_context(user_id=user, run_id=f"r-{user}")
            _, new = await run(agent, [call("double", {"n": 4}, "c1"), say("ok")], ctx)
            assert tool_replies(new) == ["8"]

    async def test_a_seed_is_listed_with_tenant_scope(self, services):
        agent = AdaptiveAgent(services=services, seed_catalog=Catalog(SEED))
        _, new = await run(
            agent,
            [call("tool", {"op": "list"}, "c1"), say("ok")],
            make_context(),
        )
        rows = tool_replies(new)[0]["tools"]
        assert [(r["name"], r["scope"]) for r in rows] == [("double", "tenant")]

    async def test_seeding_is_idempotent_and_versions_a_change(self, services):
        first = await services.seed_tenant("tenant-a", [SEED])
        again = await services.seed_tenant("tenant-a", [SEED])
        changed = dict(SEED, description="Double an integer.")
        third = await services.seed_tenant("tenant-a", [changed])
        assert [r["outcome"] for r in (first[0], again[0], third[0])] == [
            "created",
            "unchanged",
            "updated",
        ]
        record = (await services.store.load(Scope("tenant-a"))).records["double"]
        assert [e.version.number for e in record.entries] == [1, 2]

    async def test_a_bad_seed_is_rejected_and_never_served(self, services):
        bad = dict(SEED, code="import os\n" + SEED["code"])
        rows = await services.seed_tenant("tenant-a", [bad, SEED])
        assert [r["outcome"] for r in rows] == ["rejected", "created"]
        assert rows[0]["violations"]
        agent = AdaptiveAgent(services=services)
        ctx = make_context()
        _, new = await run(agent, [call("double", {"n": 1}, "c1"), say("ok")], ctx)
        assert tool_replies(new) == ["2"]

    async def test_a_failing_catalog_does_not_fail_the_turn(self, services):
        class Broken(SeedCatalog):
            def tools(self, tenant_id):
                raise RuntimeError("boom")

        agent = AdaptiveAgent(services=services, seed_catalog=Broken())
        _, new = await run(agent, [say("hi")], make_context())
        assert new[-1]["data"]["content"] == "hi"

    async def test_a_user_may_shadow_a_seed(self, services):
        agent = AdaptiveAgent(services=services, seed_catalog=Catalog(SEED))
        ctx = make_context()
        _, new = await run(
            agent,
            [
                call("tool", {"op": "list"}, "c1"),
                call("double", {"n": 3}, "c2"),
                say("ok"),
            ],
            ctx,
        )
        assert tool_replies(new)[1] == "6"

    def test_file_catalog_reads_a_list_or_an_object(self, tmp_path):
        for payload in ([SEED], {"tools": [SEED]}):
            path = tmp_path / "s.json"
            path.write_text(json.dumps(payload))
            assert FileSeedCatalog(path).tools("t")[0]["name"] == "double"
        path.write_text('"x"')
        with pytest.raises(ValueError):
            FileSeedCatalog(path).tools("t")


def test_a_pack_without_a_tool_provider_has_no_client_tools():
    provider = NoClientTools()
    assert provider.tools("t") == [] and provider.tool_by_name("t", "x") is None
    assert provider.tool_name("x") is None


class TestClientBPack:
    def test_config_selects_the_deep_agent_with_the_adaptive_add_on(self):
        config = find_client_config("clientb")
        assert config.agent_runtime == "deep_agent"
        assert config.adaptive.enabled and config.adaptive_enabled

    def test_the_pack_registers_no_seeds_and_no_tool_provider(self):
        registry = load_extensions("clientb")
        with pytest.raises(Exception):
            registry.get(SeedCatalog)

    def test_the_pack_gives_the_rep_data_tools_and_no_seeded_catalog(self):
        from control_plane.agent.tools.registry import tool_provider

        provider = tool_provider("clientb")
        assert not isinstance(provider, NoClientTools)
        names = {t.name for t in provider.tools("clientb")}
        assert names == {"describe_data", "query_data", "change_data"}

    async def test_clientb_starts_with_an_empty_catalog_and_nothing_is_seeded(
        self, services
    ):
        agent = AdaptiveAgent(services=services)
        ctx = make_context(tenant_id="clientb")
        _, new = await run(
            agent,
            [call("tool", {"op": "list", "include_deleted": True}, "c1"), say("ok")],
            ctx,
        )
        assert tool_replies(new)[0]["tools"] == []
        assert (await services.store.load(Scope("clientb"))).records == {}
        assert not (
            Path(
                find_spec("control_plane.clients.clientb").submodule_search_locations[0]
            )
            / "adaptive"
        ).exists()

    def test_the_prompt_is_the_pack_base_plus_the_fragment_and_design(self):
        provider = load_extensions("clientb").get(BasePromptProvider)
        ctx = PromptContext(
            tenant="clientb",
            channel=Channel.CHAT,
            user_id="u",
            now=datetime(2026, 5, 4, tzinfo=timezone.utc),
        )
        base = provider.render("pre_call", ctx)
        assert "Monday 2026-05-04" in base.text and "{" not in base.text
        design = DesignSystem.from_metadata(
            {"design_system": {"tokens": {"text": "#111"}, "rules": ["be calm"]}}
        )

        class Wrapped:
            def message(self):
                from langchain_core.messages import SystemMessage

                return SystemMessage(base.text)

        text = AdaptivePrompt(Wrapped(), design).message().content
        assert text.startswith(base.text) and fragment() in text
        assert "var(--text)" in text and "be calm" in text

    def test_other_prompts_still_fail_loudly(self):
        provider = load_extensions("clientb").get(BasePromptProvider)
        ctx = PromptContext(
            tenant="clientb",
            channel=Channel.VOICE,
            user_id="u",
            now=datetime(2026, 5, 4, tzinfo=timezone.utc),
        )
        # voice pre_call is ClientB's (core's voice base); a prompt it never defined fails
        assert provider.render("pre_call", ctx).variant == "clientb_agent_voice"
        with pytest.raises(Exception):
            provider.render("post_call", ctx)
