"""Core's builtin tools: the registry, the kernel's check of a client's
``builtin_tools``, and how a session's tools and a voice call find them."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from control_plane.agent.domain.errors import UnknownPlugin
from control_plane.agent.kernel import AgentKernel
from control_plane.agent.tools import registry
from control_plane.agent.tools.base import BaseTool
from control_plane.agent.tools.builtin import (
    BUILTIN_TOOLS,
    BuiltinRef,
    builtin_tool_class,
    builtin_tool_spec,
    check_builtin_names,
)
from control_plane.agent.tools.builtin.load_skill import LoadSkill
from control_plane.agent.tools.builtin.python_executor import (
    CodeScope,
    PythonExecutor,
)
from control_plane.agent.tools.builtin.render_chart import RenderChart
from control_plane.agent.tools.builtin.render_table import RenderTable
from control_plane.tenancy.domain.client_config import ClientConfig
from control_plane.tenancy.services.client_config import load_client_config

NAMES = ["ask_agent", "load_skill", "python_executor", "render_chart", "render_table"]


class _Tool(BaseTool):
    def __init__(self, name, spec=None):
        self.name = name
        self.spec = spec

    async def run(self, args, config=None):
        return {"context": self.name, "extra_kwargs": {}}


# -- the registry ---------------------------------------------------------------


def test_the_registry_holds_the_generic_tools():
    assert sorted(BUILTIN_TOOLS) == NAMES


@pytest.mark.parametrize(
    "name, cls",
    [
        ("python_executor", PythonExecutor),
        ("render_chart", RenderChart),
        ("render_table", RenderTable),
        ("load_skill", LoadSkill),
    ],
)
def test_each_builtin_is_a_base_tool_with_its_spec(name, cls):
    assert builtin_tool_class(name) is cls
    assert issubclass(cls, BaseTool)
    tool = cls(CodeScope()) if name == "python_executor" else cls()
    assert tool.name == name
    assert tool.spec.name == name
    assert tool.spec is not None and tool.spec.chat_description
    assert builtin_tool_spec(name).name == name


def test_the_render_tools_are_declared_on_voice():
    for name, slug in [
        ("render_chart", "render-chart"),
        ("render_table", "render-table"),
    ]:
        spec = builtin_tool_spec(name)
        assert spec.voice.endpoint_slug == slug
        assert spec.voice_description
    assert builtin_tool_spec("python_executor").voice is None
    assert builtin_tool_spec("ask_agent").voice.endpoint_slug == "ask-agent"


@pytest.mark.parametrize("names", [["nope"], ["render_chart", ""]])
def test_an_unknown_builtin_name_raises(names):
    with pytest.raises(UnknownPlugin, match="builtin tool"):
        check_builtin_names(names)


# -- the kernel and the client config -------------------------------------------


def _config(**update):
    data = load_client_config("clientb").model_dump()
    data.update(update)
    return ClientConfig.model_validate(data)


def test_a_client_with_no_builtin_tools_enables_none():
    kernel = AgentKernel.from_config(_config(builtin_tools=[]))
    assert kernel.builtin_names == ()
    assert kernel.builtin_tools == {}


def test_the_kernel_builds_the_enabled_builtins_in_config_order():
    kernel = AgentKernel.from_config(
        _config(builtin_tools=["render_table", "render_chart"])
    )
    assert kernel.check() is kernel
    tools = kernel.builtin_tools
    assert list(tools) == ["render_table", "render_chart"]
    assert isinstance(tools["render_chart"], RenderChart)
    assert kernel.builtin_tools is tools  # built once


def test_an_unknown_builtin_in_config_fails_when_the_kernel_resolves_it():
    config = _config(builtin_tools=["render_chart", "plot_everything"])
    with pytest.raises(UnknownPlugin, match="plot_everything"):
        AgentKernel.from_config(config)


@pytest.mark.parametrize(
    "value", [["render_chart", "render_chart"], [""], [" render_chart"]]
)
def test_the_config_rejects_blank_or_repeated_builtin_names(value):
    with pytest.raises(ValidationError, match="builtin_tools"):
        _config(builtin_tools=value)


def test_each_client_s_builtin_tools():
    clienta = ("python_executor", "render_chart", "render_table", "load_skill")
    assert load_client_config("clienta").builtin_tools == clienta
    # Playground reuses J&J's extensions, so the same builtins.
    assert load_client_config("playground").builtin_tools == clienta
    # Gene's legacy provider binds its own python_executor; ClientB's voice
    # agent delegates to the chat agent.
    assert load_client_config("gene").builtin_tools == ()
    assert load_client_config("clientb").builtin_tools == ("ask_agent",)
    for client in ("clienta", "playground", "gene", "clientb"):
        AgentKernel.from_config(load_client_config(client)).check()


# -- a session's tools ------------------------------------------------------------


@pytest.fixture
def builtins(monkeypatch):
    tools = {
        "render_chart": _Tool("render_chart"),
        "render_table": _Tool("render_table"),
    }
    monkeypatch.setattr(registry, "enabled_builtins", lambda: tools)
    return tools


def test_a_placed_builtin_takes_its_place_and_the_rest_go_first(builtins):
    a, b = _Tool("a"), _Tool("b")
    full = [a, BuiltinRef("render_table"), b]
    resolved = registry.with_builtins(full, full)
    assert resolved == [builtins["render_chart"], a, builtins["render_table"], b]


def test_a_tier_list_without_the_placed_builtin_does_not_get_it(builtins):
    a = _Tool("a")
    full = [a, BuiltinRef("render_table"), BuiltinRef("render_chart")]
    assert registry.with_builtins([a], full) == [a]


def test_a_placed_builtin_the_client_does_not_enable_is_dropped(builtins):
    a = _Tool("a")
    full = [BuiltinRef("python_executor"), a]
    resolved = registry.with_builtins(full, full)
    assert [t.name for t in resolved] == ["render_chart", "render_table", "a"]


def test_session_tools_bind_the_builtins_still_filtered(builtins, monkeypatch):
    provider = MagicMock()
    a = _Tool("a")
    provider.tools.return_value = [a, BuiltinRef("render_table")]
    provider.tools_for_session.return_value = [a, BuiltinRef("render_table")]
    monkeypatch.setattr(registry, "tool_provider", lambda tenant: provider)
    text = registry.session_tools("acme", None, "rep", "text")
    assert [t.name for t in text] == ["render_chart", "a", "render_table"]
    # Voice sessions still drop render_table, the builtin included.
    voice = registry.session_tools("acme", None, "rep", "voice")
    assert [t.name for t in voice] == ["render_chart", "a"]


def test_voice_resolves_an_enabled_builtin_by_slug_then_the_provider(monkeypatch):
    chart = RenderChart()
    monkeypatch.setattr(registry, "enabled_builtins", lambda: {"render_chart": chart})
    provider = MagicMock()
    provider.tool_name.side_effect = {"get-x": "get_x"}.get
    provider.tool_by_name.side_effect = lambda tenant, name: SimpleNamespace(name=name)
    monkeypatch.setattr(registry, "tool_provider", lambda tenant: provider)

    assert registry.route_tool_name("acme", "render-chart") == "render_chart"
    assert registry.route_tool_name("acme", "get-x") == "get_x"
    assert registry.route_tool_name("acme", "render-table") is None
    assert registry.tool_by_name("acme", "render_chart") is chart
    assert registry.tool_by_name("acme", "get_x").name == "get_x"
