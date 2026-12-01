"""Docker flags and a script runner for isolated, throwaway containers.

The container gets: no network (``--network none``), a read-only root with one
size-capped ``noexec`` tmpfs, a non-root user, no capabilities, no new
privileges, a private IPC namespace, memory/cpu/pids/ulimit caps and the label
``harness=1`` (so a runner of this repo finds and removes exactly its own
containers). Its environment is EMPTY apart from two harmless variables and the
``env`` the caller declares: nothing is inherited from the host process, which
is what keeps a database password out of reach of model-written code.

``run_script_isolated`` feeds a script on stdin (nothing is mounted from the
host), enforces a wall-clock timeout and an output cap, and always kills and
removes the container. It fails closed: no docker, daemon or image is a failed
run, never a fallback to running on the host.
"""

from __future__ import annotations

import asyncio
import dataclasses
import secrets
from typing import Mapping

DEFAULT_IMAGE = "python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535"  # pinned by digest
LABEL = "harness=1"
MAX_OUTPUT_BYTES = 1_000_000


@dataclasses.dataclass(frozen=True)
class IsolationProfile:
    memory: str = "128m"
    cpus: str = "1"
    pids: int = 64
    tmpfs_size: str = "16m"
    labels: tuple[str, ...] = (LABEL,)
    #: Variables the tool declared it needs (name -> value). Empty by default.
    env: Mapping[str, str] = dataclasses.field(default_factory=dict)


def isolation_flags(
    name: str, profile: IsolationProfile = IsolationProfile()
) -> list[str]:
    """Every isolation flag of ``docker run``, in one place (tests assert on it)."""
    flags = [
        "--rm",
        "-i",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "10001:10001",
        "--ipc",
        "private",
        "--memory",
        profile.memory,
        "--memory-swap",
        profile.memory,
        "--cpus",
        profile.cpus,
        "--pids-limit",
        str(profile.pids),
        "--ulimit",
        "nofile=64:64",
        "--ulimit",
        "core=0",
        "--ulimit",
        "fsize=2000000:2000000",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,nodev,size={profile.tmpfs_size},mode=1777",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "HOME=/tmp",
    ]
    for key, value in profile.env.items():
        flags += ["-e", f"{key}={value}"]
    for label in profile.labels:
        flags += ["--label", label]
    return flags


async def remove_container(docker: str, name: str) -> None:
    """Kill and remove ``name`` (killing the CLI does not stop the container)."""
    for argv in ([docker, "kill", name], [docker, "rm", "-f", name]):
        try:
            helper = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(helper.wait(), 15)
        except (OSError, asyncio.TimeoutError):
            continue


async def run_script_isolated(
    code: str,
    *,
    image: str = DEFAULT_IMAGE,
    timeout: float = 15.0,
    profile: IsolationProfile = IsolationProfile(),
    docker: str = "docker",
    max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> tuple[int, str]:
    """Run ``code`` in a fresh isolated container: ``(exit code, output)``.

    The output is stdout, then stderr after a ``STDERR:`` line (the same shape
    as the executor service). A timeout answers ``(1, "... timed out ...")``."""
    name = f"harness-pure-{secrets.token_hex(8)}"
    argv = [docker, "run", *isolation_flags(name, profile), image, "python", "-I", "-"]
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as error:
        return 1, f"Sandbox error: cannot start docker ({type(error).__name__})"

    async def read(stream: asyncio.StreamReader) -> bytes:
        kept = bytearray()
        while chunk := await stream.read(65536):
            if len(kept) < max_output_bytes:
                kept += chunk[: max_output_bytes - len(kept)]
            else:
                process.kill()  # flooding: stop it, the cap is a hard limit
        return bytes(kept)

    async def feed() -> None:
        assert process.stdin is not None
        try:
            process.stdin.write(code.encode())
            await process.stdin.drain()
            process.stdin.close()
        except (BrokenPipeError, ConnectionResetError):
            pass

    assert process.stdout is not None and process.stderr is not None
    try:
        out, err, _ = await asyncio.wait_for(
            asyncio.gather(read(process.stdout), read(process.stderr), feed()),
            timeout + 5,  # the harness has its own, tighter watchdog
        )
        await asyncio.wait_for(process.wait(), 10)
    except asyncio.TimeoutError:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        await remove_container(docker, name)
        return 1, f"Execution timed out after {timeout:g} seconds"
    finally:
        # --rm removes a finished container; make sure a killed one is gone too
        if process.returncode not in (0, None):
            await remove_container(docker, name)
    text = out.decode("utf-8", "replace")
    if err:
        text += "\nSTDERR:\n" + err.decode("utf-8", "replace")
    return process.returncode or 0, text or "Code executed successfully (no output)"


__all__ = [
    "DEFAULT_IMAGE",
    "IsolationProfile",
    "LABEL",
    "isolation_flags",
    "remove_container",
    "run_script_isolated",
]
