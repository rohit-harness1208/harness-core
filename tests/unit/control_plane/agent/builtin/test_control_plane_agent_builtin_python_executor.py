"""Core's builtin ``python_executor`` through a fake ``Sandbox`` plug: the
code goes to the deployment's sandbox (the kernel's), the client's
``CodeScope`` prepares it, and the result card is built as before."""

from unittest.mock import AsyncMock

import pytest

from control_plane.agent import kernel as kernel_module
from control_plane.agent.kernel import CORE_PLUGINS, SANDBOX, AgentKernel
from control_plane.agent.tools.base import Need
from control_plane.agent.tools.builtin import python_executor as mod
from control_plane.agent.tools.builtin.python_executor import CodeScope
from control_plane.agent.tools.injector import ToolInjector
from control_plane.connectors.sandbox.base import Sandbox

SUMMARY = {"summary": "s", "one_line_summary": "o", "code_steps": ["x"]}


class FakeSandbox(Sandbox):
    name = "fake"
    calls: list = []
    answer = (0, "42\n")

    async def run(self, code, *, workdir=None, timeout=15.0, data_tar_base64=None):
        FakeSandbox.calls.append({"code": code, "timeout": timeout})
        return FakeSandbox.answer


@pytest.fixture(autouse=True)
def fake_sandbox(monkeypatch):
    FakeSandbox.calls = []
    FakeSandbox.answer = (0, "42\n")
    plugins = {kind: dict(names) for kind, names in CORE_PLUGINS.items()}
    plugins[SANDBOX]["fake"] = f"{__name__}:FakeSandbox"
    kernel = AgentKernel({SANDBOX: "fake"}, registry=plugins)
    monkeypatch.setattr(kernel_module, "current_kernel", lambda: kernel)
    monkeypatch.setattr(mod, "get_summary", AsyncMock(return_value=SUMMARY))
    monkeypatch.setattr(mod, "code_scope", CodeScope)
    return FakeSandbox


async def _call(code="print(42)", **kwargs):
    return await mod.python_executor.coroutine(
        code=code, provider_user_id="rep@x.com", **kwargs
    )


@pytest.mark.asyncio
async def test_the_code_runs_in_the_deployment_s_sandbox(fake_sandbox):
    result = await _call()
    assert fake_sandbox.calls == [{"code": "print(42)", "timeout": 60.0}]
    assert result["context"] == "42\n"
    card = result["extra_kwargs"]["tool_details"]
    assert result["extra_kwargs"]["tool_display_name"] == "Python Executor"
    assert (card.code, card.execution_result, card.one_line_summary) == (
        "print(42)",
        "42\n",
        "o",
    )


@pytest.mark.asyncio
async def test_a_longer_timeout_is_kept(fake_sandbox):
    await _call(timeout=90.0)
    assert fake_sandbox.calls[0]["timeout"] == 90.0


@pytest.mark.asyncio
async def test_a_failed_run_is_prefixed_and_gets_the_scope_s_hint(
    fake_sandbox, monkeypatch
):
    class Hinting(CodeScope):
        def error_hint(self, shown_code, output):
            return f"[hint] {shown_code} / {output}"

    monkeypatch.setattr(mod, "code_scope", Hinting)
    fake_sandbox.answer = (1, "boom")
    result = await _call()
    assert result["context"] == "[exit 1]\nboom\n[hint] print(42) / boom"
    assert result["extra_kwargs"]["tool_details"].execution_result == "boom"


@pytest.mark.asyncio
async def test_the_scope_rewrites_what_runs_but_the_rep_sees_the_original(
    fake_sandbox, monkeypatch
):
    class Scoped(CodeScope):
        async def prepare(self, code, provider_user_id):
            shown = code.replace("__REP__", provider_user_id)
            return mod.PreparedCode(code=shown + " # scoped", shown_code=shown)

    monkeypatch.setattr(mod, "code_scope", Scoped)
    result = await _call("print('__REP__')")
    assert fake_sandbox.calls[0]["code"] == "print('rep@x.com') # scoped"
    assert result["extra_kwargs"]["tool_details"].code == "print('rep@x.com')"
    mod.get_summary.assert_awaited_once_with("print('rep@x.com')")


@pytest.mark.asyncio
async def test_a_rejection_skips_the_sandbox_and_the_summary(fake_sandbox, monkeypatch):
    class Rejecting(CodeScope):
        async def prepare(self, code, provider_user_id):
            return mod.PreparedCode(code=code, shown_code=code, rejection="no table")

    monkeypatch.setattr(mod, "code_scope", Rejecting)
    result = await _call()
    assert fake_sandbox.calls == []
    mod.get_summary.assert_not_awaited()
    assert result["context"] == "[exit 1]\nno table"
    assert result["extra_kwargs"]["tool_details"].summary == (
        "Code analysis unavailable"
    )


def test_the_tool_declares_the_session_values_and_fails_closed():
    tool = mod.PythonExecutor(CodeScope())
    assert dict(tool.needs) == {
        "source": Need.SOURCE,
        "provider_user_id": Need.SELECTED_REP,
        "tenant_name": Need.TENANT,
        "persona": Need.PERSONA,
        "user_email": Need.USER_EMAIL,
    }
    refusal = ToolInjector().refusal(tool, {Need.SELECTED_REP: None})
    assert refusal == "Data access is unavailable for this session."
    assert ToolInjector().refusal(tool, {Need.SELECTED_REP: "rep"}) is None


def test_the_description_is_the_scope_s_or_the_generic_one():
    generic = mod.PythonExecutor(CodeScope())
    assert generic.as_langchain().description == mod.DEFAULT_CHAT_DESCRIPTION

    class Described(CodeScope):
        chat_description = "Query the warehouse."

    described = mod.PythonExecutor(Described())
    assert described.as_langchain().description == "Query the warehouse."
    assert described.spec.chat_description == "Query the warehouse."
    # The shared tool object other sessions bind is never mutated.
    assert mod.python_executor.description == mod.DEFAULT_CHAT_DESCRIPTION
    # The model never sees the injected arguments.
    shown = described.as_langchain().tool_call_schema.model_json_schema()
    assert set(shown["properties"]) == {"code", "timeout", "user_email"}
