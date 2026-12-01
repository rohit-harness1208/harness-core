"""The agent kernel: plugins resolved from the client's config and the registry."""

import pytest
from pydantic import ValidationError

from control_plane.agent.domain.errors import UnknownPlugin
from control_plane.agent.kernel import (
    AGENT_RUNTIME,
    CORE_PLUGINS,
    DEFAULTS,
    AgentKernel,
    current_kernel,
)
from control_plane.agent.runtime.deep_agent import DeepAgent
from control_plane.agent.runtime.langgraph_agent import LangGraphAgent
from control_plane.agent.session.checkpoint import memory_checkpointer
from control_plane.agent.session.redis_stream import RedisStreamingBus
from control_plane.connectors.sandbox import ExecutorSandbox
from control_plane.tenancy.services.client_config import load_client_config


def _config(**update):
    return load_client_config("clienta").model_copy(update=update)


class TestDefaults:
    def test_core_defaults(self):
        kernel = AgentKernel()
        assert kernel.names == {
            "agent_runtime": "langgraph_agent",
            "sandbox": "executor",
            "session_store": "redis_stream",
            "checkpointer": "memory",
        }
        assert isinstance(kernel.runtime, LangGraphAgent)
        assert kernel.runtime.checkpointer is memory_checkpointer
        assert isinstance(kernel.sandbox, ExecutorSandbox)
        assert isinstance(kernel.session_store, RedisStreamingBus)

    @pytest.mark.parametrize("client", ["clienta", "gene", "playground"])
    def test_every_client_runs_on_the_defaults(self, client):
        config = load_client_config(client)
        assert (config.agent_runtime, config.sandbox) == ("langgraph_agent", "executor")
        assert AgentKernel.from_config(config).check().names == DEFAULTS

    def test_clientb_runs_on_deep_agent(self):
        config = load_client_config("clientb")
        assert (config.agent_runtime, config.sandbox) == ("deep_agent", "executor")
        names = AgentKernel.from_config(config).check().names
        assert names == {**DEFAULTS, AGENT_RUNTIME: "deep_agent"}

    def test_clientb_has_the_adaptive_add_on_on_deep_agent(self):
        from control_plane.agent.adaptive.addon import AdaptiveAddon

        kernel = AgentKernel.from_config(load_client_config("clientb")).check()
        assert [type(addon) for addon in kernel.addons] == [AdaptiveAddon]
        assert kernel.runtime.addons == kernel.addons
        assert kernel.addons[0].config.tool_store == "memory"
        # ClientB opts into auto approval of new tools; risky capabilities still ask a person
        approvals = kernel.addons[0].config.approvals
        assert (approvals.new_tools, approvals.policy) == ("auto", "ask")

    def test_the_add_on_is_off_unless_the_client_enables_it(self):
        for client in ("clienta", "gene", "playground"):
            kernel = AgentKernel.from_config(load_client_config(client))
            assert kernel.addons == ()

    def test_one_instance_of_each_plugin(self):
        kernel = AgentKernel()
        assert kernel.session_store is kernel.session_store
        assert kernel.runtime is kernel.runtime

    def test_the_deployment_s_kernel_is_built_once(self, use_data_tenant):
        use_data_tenant("clienta")
        current_kernel.cache_clear()
        try:
            assert current_kernel() is current_kernel()
            assert current_kernel().names == DEFAULTS
        finally:
            current_kernel.cache_clear()


class TestOverrides:
    def test_the_config_picks_the_runtime(self):
        kernel = AgentKernel.from_config(_config(agent_runtime="deep_agent"))
        assert kernel.names["agent_runtime"] == "deep_agent"
        assert isinstance(kernel.check().runtime, DeepAgent)

    def test_an_explicit_choice_overrides_a_default(self):
        registry = {**CORE_PLUGINS, "sandbox": {"executor": "x:y", "local": "x:y"}}
        kernel = AgentKernel({"sandbox": "local"}, registry=registry)
        assert kernel.names["sandbox"] == "local"
        assert kernel.names["agent_runtime"] == "langgraph_agent"

    def test_a_registry_can_add_plugins(self):
        registry = {
            **CORE_PLUGINS,
            "agent_runtime": {
                **CORE_PLUGINS["agent_runtime"],
                "custom": "control_plane.agent.runtime.langgraph_agent:LangGraphAgent",
            },
        }
        kernel = AgentKernel({"agent_runtime": "custom"}, registry=registry)
        assert isinstance(kernel.runtime, LangGraphAgent)


class TestFailsClearly:
    def test_unknown_plugin(self):
        with pytest.raises(UnknownPlugin) as raised:
            AgentKernel({"agent_runtime": "crewai"})
        assert raised.value.kind == "agent_runtime"
        assert "unknown agent_runtime plugin 'crewai'" in str(raised.value)
        assert "deep_agent, langgraph_agent" in str(raised.value)

    @pytest.mark.parametrize("name", [None, ""])
    def test_missing_plugin(self, name):
        with pytest.raises(UnknownPlugin, match="no sandbox plugin named"):
            AgentKernel({"sandbox": name})

    def test_unknown_kind(self):
        with pytest.raises(UnknownPlugin, match="plugin kind"):
            AgentKernel({"vector_store": "pgvector"})

    def test_unknown_name_in_the_client_config(self):
        with pytest.raises(UnknownPlugin):
            AgentKernel.from_config(_config(sandbox="docker"))

    def test_a_plugin_that_cannot_be_imported_fails_the_startup_check(self):
        registry = {
            **CORE_PLUGINS,
            "sandbox": {"executor": "control_plane.no_such_module:Sandbox"},
        }
        kernel = AgentKernel(registry=registry)
        with pytest.raises(ModuleNotFoundError):
            kernel.check()

    def test_the_config_rejects_a_blank_name(self):
        data = load_client_config("clienta").model_dump()
        with pytest.raises(ValidationError):
            type(load_client_config("clienta")).model_validate(
                {**data, "agent_runtime": " "}
            )
