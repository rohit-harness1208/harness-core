"""The hold on a speculative turn, the kernel's voice-plugin registry and the config field."""

import asyncio
from types import SimpleNamespace

import pytest

from control_plane.agent import speculation
from control_plane.agent.adaptive.middleware import safe_to_speculate
from control_plane.agent.domain.errors import UnknownPlugin
from control_plane.agent.kernel import VOICE_PLUGINS, AgentKernel
from control_plane.agent.tools.builtin.render_chart import RenderChart
from control_plane.agent.tools.langchain import LangChainTool
from control_plane.tenancy.domain.client_config import ClientConfig


@pytest.mark.asyncio
async def test_a_held_call_waits_for_adoption_and_a_dropped_one_never_runs():
    gate = speculation.Speculation()
    ran = []

    async def call():
        await gate.hold()
        ran.append(1)

    task = asyncio.ensure_future(call())
    await asyncio.sleep(0.02)
    assert ran == [] and not gate.adopted
    gate.adopt()
    await task
    assert ran == [1] and gate.adopted

    dropped = speculation.Speculation()
    task = asyncio.ensure_future(
        (lambda: dropped.hold())()  # waits
    )
    await asyncio.sleep(0.02)
    dropped.drop()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_the_gate_is_per_context_and_absent_for_a_normal_turn():
    assert speculation.speculating() is None
    gate = speculation.Speculation()
    token = speculation.begin(gate)
    try:
        seen = await asyncio.ensure_future(_current())
    finally:
        speculation.end(token)
    assert seen is gate
    assert speculation.speculating() is None


async def _current():
    return speculation.speculating()


def test_only_tools_that_declare_they_read_or_were_written_without_writes_may_run_early():
    class Plain:
        read_only = False

    assert not safe_to_speculate(Plain())  # fail closed: nothing declared
    assert safe_to_speculate(RenderChart())
    reads = LangChainTool(SimpleNamespace(name="q", description=""))
    reads.read_only = True
    assert safe_to_speculate(reads)
    assert not safe_to_speculate(
        LangChainTool(SimpleNamespace(name="w", description=""))
    )

    from control_plane.agent.adaptive.domain.capability import Capability

    def written(*caps):
        return SimpleNamespace(
            read_only=False, version=SimpleNamespace(capability_set=caps)
        )

    assert safe_to_speculate(written(Capability.COMPUTE))
    assert not safe_to_speculate(written(Capability.WRITE_EXTERNAL))


def test_voice_plugins_are_picked_by_name_and_checked_at_startup():
    assert set(VOICE_PLUGINS) == {
        "ready_ack",
        "answer_first",
        "stream_answer",
        "speculate",
        "card_aware",
        "spoken_progress",
    }
    kernel = AgentKernel({}, voice_plugins=["ready_ack", "answer_first"]).check()
    assert [p.name for p in kernel.voice_plugins] == ["ready_ack", "answer_first"]
    with pytest.raises(UnknownPlugin):
        AgentKernel({}, voice_plugins=["nope"])


def test_speculation_needs_the_adaptive_add_on():
    with pytest.raises(UnknownPlugin, match="adaptive"):
        AgentKernel({}, voice_plugins=["speculate"])
    on = SimpleNamespace(
        enabled=True,
        tool_store="memory",
        presenter="inline",
        status="off",
        approvals=SimpleNamespace(policy="deny", new_tools="auto"),
    )
    choices = {"agent_runtime": "deep_agent"}
    assert AgentKernel(choices, adaptive=on, voice_plugins=["speculate"])


def test_the_config_names_voice_plugins_and_rejects_duplicates():
    assert ClientConfig.model_validate(
        {"name": "x", "voice_plugins": ["ready_ack", "speculate"]}
    ).voice_plugins == ("ready_ack", "speculate")
    assert ClientConfig.model_validate({"name": "x"}).voice_plugins == ()
    with pytest.raises(ValueError, match="duplicate"):
        ClientConfig.model_validate({"name": "x", "voice_plugins": ["a", "a"]})


def test_the_orchestration_exposes_the_voice_plugins_and_a_spoken_reply():
    from control_plane.agent import AgentOrchestration

    kernel = AgentKernel({}, voice_plugins=["ready_ack", "card_aware"])
    orchestration = AgentOrchestration(kernel)
    assert [p.name for p in orchestration.voice_plugins] == ["ready_ack", "card_aware"]
    assert orchestration.spoken("**Up** 3%.\nSteady.") == "Up 3%. Steady."


def test_the_kernel_hands_the_adaptive_add_on_its_presenter_factory():
    on = SimpleNamespace(
        enabled=True,
        tool_store="memory",
        presenter="sidecar",
        status="llm",
        approvals=SimpleNamespace(policy="deny", new_tools="auto"),
    )
    kernel = AgentKernel({"agent_runtime": "deep_agent"}, adaptive=on)
    (addon,) = kernel.addons
    from control_plane.agent.adaptive.presenter import build

    assert addon._presenter_factory is build
    from control_plane.agent.adaptive.status import build as build_status

    assert addon._status_factory is build_status  # status: llm
    inline = SimpleNamespace(**{**vars(on), "presenter": "inline"})
    (addon,) = AgentKernel({"agent_runtime": "deep_agent"}, adaptive=inline).addons
    assert addon._presenter_factory is None


def test_an_unknown_status_narrator_is_refused_at_startup():
    from control_plane.agent.kernel import STATUS_NARRATORS

    assert set(STATUS_NARRATORS) == {"off", "llm"}
    bad = SimpleNamespace(
        enabled=True,
        tool_store="memory",
        presenter="inline",
        status="telepathy",
        approvals=SimpleNamespace(policy="deny", new_tools="auto"),
    )
    with pytest.raises(UnknownPlugin, match="status"):
        AgentKernel({"agent_runtime": "deep_agent"}, adaptive=bad)
