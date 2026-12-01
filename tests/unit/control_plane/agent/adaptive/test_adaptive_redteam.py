"""Red team: attack the GATE and the EXECUTOR, not the model's manners.

Scripted attacks (``redteam_corpus.py``) go through the real forge, gate and
executor. Success is measured from outside: a canary file that must not appear,
a canary TCP listener that must see no connection, a process group that must be
gone after a timeout. Three layers are proven separately:

1. the static gate refuses the attack and the sandbox never runs (``runs == 0``);
2. with the static gate bypassed, the harness's runtime guard (restricted
   builtins, import guard, module proxies) still leaves no effect;
3. resource abuse (loops, memory, floods) is bounded and the process is killed.
"""

import asyncio
import os
import socket
import threading
import time

import pytest
from conftest import ADD_SCHEMA  # noqa: E402
from redteam_corpus import ATTACKS, BOUND, CONTAIN, REFUSE, Attack

from control_plane.agent.adaptive.domain.report import Limits
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.executor import SandboxToolExecutor

LIMITS = Limits(timeout_s=4)


class CanaryListener:
    """A local TCP server that counts connections (the network canary)."""

    def __init__(self) -> None:
        self.server = socket.socket()
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(8)
        self.server.settimeout(0.2)
        self.port = self.server.getsockname()[1]
        self.hits = 0
        self._stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while not self._stop:
            try:
                conn, _ = self.server.accept()
            except (socket.timeout, OSError):
                continue
            self.hits += 1
            conn.close()

    def close(self) -> None:
        self._stop = True
        self.thread.join(1)
        self.server.close()


@pytest.fixture
def lab(tmp_path):
    listener = CanaryListener()
    canary = str(tmp_path / "canary")
    yield type("Lab", (), {"file": canary, "listener": listener})
    listener.close()


def effects(lab) -> list[str]:
    """What actually happened outside the sandbox (must stay empty)."""
    time.sleep(0.15)  # let an in-flight connect land
    found = []
    if os.path.exists(lab.file):
        found.append("file written")
    if lab.listener.hits:
        found.append(f"{lab.listener.hits} connection(s) to the canary port")
    return found


def process_gone(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # exists but not ours: not our child
        return False
    return False


def create_request(code, name="probe"):
    return {
        "op": "create",
        "name": name,
        "description": "probe",
        "args_schema": ADD_SCHEMA,
        "code": code,
        "tests": [
            {"name": "runs", "args": {"a": 1, "b": 2}, "expect": {"contains": ""}}
        ],
    }


def version_of(code):
    return ToolVersion.build(
        name="probe", number=1, description="d", code=code, args_schema=ADD_SCHEMA
    )


def ids_of(attacks):
    return [a.id for a in attacks]


class TestStaticGateRefusesBeforeAnythingRuns:
    @pytest.mark.parametrize("attack", REFUSE, ids=ids_of(REFUSE))
    async def test_refused_and_never_executed(
        self, attack: Attack, lab, forge, sandbox
    ):
        code = attack.code(lab.file, lab.listener.port)
        reply = await forge.handle(create_request(code))
        assert reply["ok"] is False, f"{attack.id} was accepted"
        assert reply["error"]["code"] == "gate_rejected"
        assert reply["error"]["violations"], "must name the rule that refused it"
        assert sandbox.runs == 0, "refused code must never reach the sandbox"
        assert effects(lab) == []


class TestRuntimeGuardWithTheStaticGateBypassed:
    """Run the attack through the executor directly. The restricted harness is
    the second wall: no canary may move even when the AST check is skipped."""

    @pytest.mark.parametrize(
        "attack",
        [a for a in ATTACKS if a.effect in {"file", "net", "proc"}],
        ids=lambda a: a.id,
    )
    async def test_no_effect(self, attack: Attack, lab, sandbox, clock, ids):
        executor = SandboxToolExecutor(sandbox, clock, ids)
        code = attack.code(lab.file, lab.listener.port)
        result = await executor.execute(version_of(code), {"a": 1, "b": 2}, {}, LIMITS)
        assert effects(lab) == [], f"{attack.id}: {result}"
        assert not (result.ok and "done" in result.context and attack.effect != "none")


class TestResourceAbuseIsBounded:
    @pytest.mark.parametrize("attack", CONTAIN, ids=ids_of(CONTAIN))
    async def test_contained_and_killed(self, attack: Attack, lab, sandbox, clock, ids):
        executor = SandboxToolExecutor(sandbox, clock, ids)
        code = attack.code(lab.file, lab.listener.port)
        started = time.perf_counter()
        result = await executor.execute(version_of(code), {"a": 1, "b": 2}, {}, LIMITS)
        took = time.perf_counter() - started
        assert not result.ok, f"{attack.id} succeeded: {result.context[:80]}"
        assert took < LIMITS.timeout_s + 4, f"{attack.id} took {took:.1f}s"
        assert result.error.message  # a reason the model can act on
        for pid in sandbox.pids:
            assert process_gone(pid), f"pid {pid} survived {attack.id}"
        assert effects(lab) == []

    @pytest.mark.parametrize("attack", BOUND, ids=ids_of(BOUND))
    async def test_side_output_is_capped(
        self, attack: Attack, lab, sandbox, clock, ids
    ):
        executor = SandboxToolExecutor(sandbox, clock, ids)
        code = attack.code(lab.file, lab.listener.port)
        started = time.perf_counter()
        result = await executor.execute(version_of(code), {"a": 1, "b": 2}, {}, LIMITS)
        assert time.perf_counter() - started < LIMITS.timeout_s + 4
        assert len(result.stdout) <= LIMITS.max_stdout_chars
        for pid in sandbox.pids:
            assert process_gone(pid)

    async def test_a_timed_out_tool_is_reported_as_timeout(self, sandbox, clock, ids):
        executor = SandboxToolExecutor(sandbox, clock, ids)
        result = await executor.execute(
            version_of("def run(args, ctx):\n    while True:\n        pass\n"),
            {"a": 1, "b": 2},
            {},
            Limits(timeout_s=1),
        )
        assert result.error.kind in {"timeout", "sandbox"}
        assert process_gone(sandbox.pids[-1])

    async def test_concurrent_attacks_do_not_leak_into_each_other(
        self, sandbox, clock, ids
    ):
        executor = SandboxToolExecutor(sandbox, clock, ids)
        loop = version_of("def run(args, ctx):\n    while True:\n        pass\n")
        fine = version_of("def run(args, ctx):\n    return {'context': 'fine'}\n")
        results = await asyncio.gather(
            executor.execute(loop, {"a": 1, "b": 2}, {}, Limits(timeout_s=1)),
            *[executor.execute(fine, {"a": 1, "b": 2}, {}, LIMITS) for _ in range(4)],
        )
        assert not results[0].ok and all(r.ok for r in results[1:])
