"""Test seams: deterministic clock and ids, a no-Docker sandbox, a scripted
model and fault injection. Used by the tests and by anyone trying the loop
locally; nothing here is used in production wiring.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import tempfile
from typing import Any, Callable, Iterable, Optional, Sequence, Union

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from control_plane.agent.adaptive.domain.events import Actor, Envelope, Event
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.ports import Clock, IdGen, Snapshot, ToolStore
from control_plane.connectors.sandbox.base import Sandbox
from control_plane.connectors.sandbox.stdio_draft import (
    RUNNER_SOURCE,
    StdioDraftSandbox,
)


class FakeClock(Clock):
    """Virtual time: each ``now_ms`` read advances by ``step`` ms."""

    def __init__(self, start_ms: int = 1_700_000_000_000, step: int = 1) -> None:
        self._wall = start_ms
        self._mono = 0
        self.step = step

    def now_ms(self) -> int:
        self._wall += self.step
        return self._wall

    def monotonic_ms(self) -> int:
        return self._mono

    def advance(self, ms: int) -> None:
        self._mono += ms

    def set_wall(self, ms: int) -> None:
        """Step the wall clock (even backwards); monotonic time is unaffected."""
        self._wall = ms


class SequentialIds(IdGen):
    def __init__(self, prefix: str = "id") -> None:
        self.prefix = prefix
        self.count = 0

    def new_id(self) -> str:
        self.count += 1
        return f"{self.prefix}{self.count}"


def _limit_child(timeout: float) -> Callable[[], None]:
    def apply() -> None:
        import resource

        for name, value in (
            ("RLIMIT_CPU", int(timeout) + 2),
            ("RLIMIT_FSIZE", 1_000_000),
            ("RLIMIT_NOFILE", 64),
            ("RLIMIT_AS", 1_000_000_000),
        ):
            try:
                resource.setrlimit(getattr(resource, name), (value, value))
            except (ValueError, OSError):
                pass  # not every platform allows every limit

    return apply


class FakeSandbox(Sandbox):
    """Runs the script in a restricted subprocess (isolated interpreter, empty
    environment, temp cwd, rlimits, its own process group, hard timeout).

    For tests and local tries only: it stands in for the sandbox service so
    nothing needs Docker. It is NOT a security boundary.
    """

    name = "fake_subprocess"

    def __init__(self) -> None:
        self.runs = 0
        #: pid of every child started (each is its own process group), so a
        #: test can prove that a timed-out run was killed.
        self.pids: list[int] = []

    async def run(
        self,
        code: str,
        *,
        workdir: Optional[str] = None,
        timeout: float = 15.0,
        data_tar_base64: Optional[str] = None,
    ) -> tuple[int, str]:
        self.runs += 1
        with tempfile.TemporaryDirectory() as cwd:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                "-S",
                "-",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env={},
                cwd=cwd,
                preexec_fn=_limit_child(timeout),
                start_new_session=True,
            )
            self.pids.append(process.pid)
            try:
                out, _ = await asyncio.wait_for(
                    process.communicate(code.encode("utf-8")), timeout
                )
            except asyncio.TimeoutError:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()
                return 1, f"Execution timed out after {timeout} seconds"
        text = out.decode("utf-8", "replace")[:1_000_000]
        return process.returncode or 0, text


class FakeDraftSandbox(StdioDraftSandbox):
    """The draft runner in a plain subprocess (empty environment, own process
    group): the same channel and host-side limits as the Docker adapter, but NOT
    a boundary (it has network access). For tests that exercise the mediated
    channel without Docker."""

    name = "fake_subprocess_draft"

    def command(self, name: str) -> list[str]:
        return [sys.executable, "-I", "-c", RUNNER_SOURCE]

    def spawn_env(self) -> dict[str, str]:
        return {}

    async def cleanup(self, name: str, process: asyncio.subprocess.Process) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class ScriptedModel:
    """Stands in for ``AgentModel`` with a script of replies (no network).

    Each step is an ``AIMessage`` or a callable ``(messages) -> AIMessage`` (so
    a step can read the last tool result). ``binds`` records the tool names
    each time the model is re-bound.
    """

    def __init__(self, steps: Iterable[Union[AIMessage, Callable[[list], AIMessage]]]):
        self.steps = list(steps)
        self.binds: list[list[str]] = []
        self.calls: list[list] = []
        self.system_prompts: list[str] = []
        self._n = 0

    def build(self, prompt: Any, tools: list) -> ScriptedModel:
        self.binds.append([tool.name for tool in tools])
        return self

    def request_kwargs(self, cache_key: str) -> dict:
        return {}

    def history(self, messages: list) -> list:
        return messages

    async def ainvoke(
        self, messages: list, config: Any = None, **kwargs: Any
    ) -> AIMessage:
        return self.next_reply(messages)

    def next_reply(self, messages: list) -> AIMessage:
        self.calls.append(list(messages))
        self.system_prompts.append(str(messages[0].content))
        if not self.steps:
            raise AssertionError("the scripted model ran out of steps")
        step = self.steps.pop(0)
        message = step(messages) if callable(step) else step
        self._n += 1
        return message.model_copy(update={"id": f"scripted-{self._n}"})

    def chat_model(self, prompt: Any = None) -> Any:
        """The same script as a LangChain chat model, for engines that build their
        own agent (``DeepAgentsEngine``): no network, the same recorded calls."""
        return ScriptedChatModel(script=self)


#: deepagents' own tools (planning, virtual files, sub-agents): not what a test about the
#: adaptive tools asks about, so the scripted model leaves them out of ``binds``
DEEP_AGENT_OWN_TOOLS = frozenset(
    {
        "ls",
        "read_file",
        "write_file",
        "edit_file",
        "delete",
        "glob",
        "grep",
        "task",
        "write_todos",
        "execute",
    }
)


class ScriptedChatModel(BaseChatModel):
    """``ScriptedModel`` as a LangChain ``BaseChatModel`` (tools are bound by name only:
    the script decides what is called)."""

    script: Any

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        names = [getattr(tool, "name", None) for tool in tools]
        self.script.binds.append([n for n in names if n not in DEEP_AGENT_OWN_TOOLS])
        return self

    def _generate(
        self, messages: list, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        reply = self.script.next_reply(messages)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    async def _agenerate(
        self, messages: list, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        # through the script's own ``ainvoke``, so a test model that overrides it (a
        # slow one, a failing one) behaves the same on the deep agent
        reply = await self.script.ainvoke(messages)
        return ChatResult(generations=[ChatGeneration(message=reply)])


def call(name: str, args: dict, call_id: str) -> AIMessage:
    """An assistant turn that calls one tool."""
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def say(text: str) -> AIMessage:
    return AIMessage(content=text)


class FaultyStore(ToolStore):
    """Wraps a store and fails ``append`` when ``fail(events)`` says so."""

    def __init__(
        self, inner: ToolStore, fail: Callable[[Sequence[Event]], bool]
    ) -> None:
        self.inner = inner
        self.fail = fail
        self.failures = 0

    async def load(self, scope: Scope) -> Snapshot:
        return await self.inner.load(scope)

    async def read_log(self, scope: Scope, after_seq: int = 0) -> list[Envelope]:
        return await self.inner.read_log(scope, after_seq)

    async def append(
        self, scope, events, *, actor: Actor, expected_catalog_version=None
    ):
        if self.fail(events):
            self.failures += 1
            raise OSError("injected store failure")
        return await self.inner.append(
            scope,
            events,
            actor=actor,
            expected_catalog_version=expected_catalog_version,
        )


__all__ = [
    "FakeClock",
    "FakeDraftSandbox",
    "FakeSandbox",
    "FaultyStore",
    "ScriptedModel",
    "SequentialIds",
    "call",
    "say",
]
