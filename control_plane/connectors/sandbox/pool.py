"""A warm pool of single-use interpreter workers behind the ``Sandbox`` port.

Starting a Python interpreter (and importing what the harness script needs)
costs time on every run. This ``Sandbox`` keeps ``size`` workers already
started, waiting on stdin with those imports done; a run takes one, writes the
script, collects the output and discards it; a replacement is started in the
background. Every run still gets a fresh process, so no state leaks between
runs, and a worker is killed (process group) on timeout.

Honest scope: this pools LOCAL interpreter processes, with the same limits as
the dev ``FakeSandbox`` (isolated interpreter, empty environment, temp cwd,
rlimits). It is not a security boundary and does not replace the container
service (``ExecutorSandbox``), which has its own server-side pool. It exists so
a self-hosted or dev deployment, and the harness's own tests, do not pay
interpreter startup per tool call, and so the saving is measurable. Wrap or
replace it per deployment behind the same port.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import tempfile
import time
from typing import Optional

from control_plane.connectors.sandbox.base import Sandbox

#: what the worker does before it waits: the imports the adaptive harness
#: script uses, then read the script from stdin and run it as ``__main__``.
BOOT = (
    "import sys, json, base64, contextlib, io, traceback, hashlib, math, re, "
    "datetime, collections, itertools, functools, statistics, decimal, "
    "fractions, string, textwrap, uuid, random, time;"
    "src = sys.stdin.read();"
    "exec(compile(src, '<sandbox>', 'exec'), {'__name__': '__main__'})"
)


def _limits(timeout: float):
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
                pass

    return apply


class _Worker:
    def __init__(
        self, process: asyncio.subprocess.Process, cwd: tempfile.TemporaryDirectory
    ):
        self.process, self.cwd, self.born = process, cwd, time.monotonic()

    def discard(self) -> None:
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        self.cwd.cleanup()


class WarmPoolSandbox(Sandbox):
    name = "warm_pool"

    def __init__(
        self,
        size: int = 4,
        *,
        max_idle_s: float = 120.0,
        cpu_limit_s: float = 15.0,
    ) -> None:
        if size < 1:
            raise ValueError("size is at least 1")
        self.size, self.max_idle_s, self.cpu_limit_s = size, max_idle_s, cpu_limit_s
        self._idle: list[_Worker] = []
        self._pending = 0
        self._closed = False
        self._tasks: set[asyncio.Task] = set()
        self.hits = self.misses = self.spawned = 0

    # ---------- pool ----------

    async def _spawn(self) -> _Worker:
        cwd = tempfile.TemporaryDirectory()
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-S",
            "-c",
            BOOT,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={},
            cwd=cwd.name,
            preexec_fn=_limits(self.cpu_limit_s),
            start_new_session=True,
        )
        self.spawned += 1
        return _Worker(process, cwd)

    async def _fill(self) -> None:
        try:
            worker = await self._spawn()
        except Exception:
            self._pending -= 1
            return
        self._pending -= 1
        if self._closed:
            worker.discard()
        else:
            self._idle.append(worker)

    def _top_up(self) -> None:
        while not self._closed and len(self._idle) + self._pending < self.size:
            self._pending += 1
            task = asyncio.create_task(self._fill())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def start(self) -> None:
        """Pre-warm the pool (call at process start; ``run`` also tops up)."""
        self._top_up()
        while len(self._idle) < self.size and self._pending:
            await asyncio.sleep(0.005)

    async def close(self) -> None:
        self._closed = True
        for task in list(self._tasks):
            task.cancel()
        for worker in self._idle:
            worker.discard()
        self._idle.clear()

    def _take(self) -> Optional[_Worker]:
        now = time.monotonic()
        while self._idle:
            worker = self._idle.pop()
            if (
                worker.process.returncode is None
                and now - worker.born <= self.max_idle_s
            ):
                return worker
            worker.discard()
        return None

    # ---------- the port ----------

    async def run(
        self,
        code: str,
        *,
        workdir: Optional[str] = None,
        timeout: float = 15.0,
        data_tar_base64: Optional[str] = None,
    ) -> tuple[int, str]:
        worker = self._take()
        if worker is None:
            self.misses += 1
            worker = await self._spawn()
        else:
            self.hits += 1
        self._top_up()
        try:
            out, _ = await asyncio.wait_for(
                worker.process.communicate(code.encode("utf-8")), timeout
            )
        except asyncio.TimeoutError:
            worker.discard()
            await worker.process.wait()
            return 1, f"Execution timed out after {timeout} seconds"
        except Exception as error:  # a plug must not raise
            worker.discard()
            return 1, f"System Error: {error}"
        worker.cwd.cleanup()
        return worker.process.returncode or 0, out.decode("utf-8", "replace")[
            :1_000_000
        ]


__all__ = ["BOOT", "WarmPoolSandbox"]
