"""``DraftSandbox`` in a Docker container: no network, one JSON channel.

Every run is ``docker run`` with the flags below (ported from harness-next's
``connector-draft.ts``); the tool's code travels over stdin (nothing is
mounted from the host, so there is no host path to escape to) and the only way
out is the host-mediated channel in ``stdio_draft.py``:

- ``--network none``: no interface but loopback; not even an allowlisted host
  is reachable directly (the host mediator is the only egress),
- ``--read-only`` root, ``--tmpfs /tmp`` (noexec, size-capped) as the only
  writable path, ``--user 10001`` (non-root), ``--cap-drop ALL``,
  ``--security-opt no-new-privileges``, ``--ipc private``,
- ``--memory``/``--memory-swap``, ``--cpus``, ``--pids-limit`` (a fork bomb stops
  at the limit), ``--ulimit nofile/core/fsize``,
- an empty environment, a unique name, and the label ``harness=1`` so a runner
  of this repo can find and remove exactly its own containers.

It fails closed: no docker binary, daemon or image means a failed run, never a
fallback to running on the host.
"""

from __future__ import annotations

import asyncio

from libs.sandbox_isolation.runner import (
    DEFAULT_IMAGE,
    LABEL,
    IsolationProfile,
    isolation_flags,
    remove_container,
)

from control_plane.connectors.sandbox.stdio_draft import (
    RUNNER_SOURCE,
    StdioDraftSandbox,
)


class DockerDraftSandbox(StdioDraftSandbox):
    def __init__(
        self,
        *,
        image: str = DEFAULT_IMAGE,
        docker: str = "docker",
        memory: str = "128m",
        cpus: str = "1",
        pids: int = 64,
        tmpfs_size: str = "16m",
        max_output_bytes: int = 4_000_000,
        extra_labels: tuple[str, ...] = (),
    ) -> None:
        super().__init__(max_output_bytes=max_output_bytes)
        self.image = image
        self.docker = docker
        self.memory = memory
        self.cpus = cpus
        self.pids = pids
        self.tmpfs_size = tmpfs_size
        self.labels = (LABEL, *extra_labels)

    def flags(self, name: str) -> list[str]:
        """Every isolation flag, in one place (a test asserts on them); shared
        with the isolated pure-tool runner through ``libs.sandbox_isolation``."""
        return isolation_flags(
            name,
            IsolationProfile(
                memory=self.memory,
                cpus=self.cpus,
                pids=self.pids,
                tmpfs_size=self.tmpfs_size,
                labels=self.labels,
            ),
        )

    def command(self, name: str) -> list[str]:
        return [
            self.docker,
            "run",
            *self.flags(name),
            self.image,
            "python",
            "-I",
            "-c",
            RUNNER_SOURCE,
        ]

    async def cleanup(self, name: str, process: asyncio.subprocess.Process) -> None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        # Killing the CLI does not stop the container: kill and remove it.
        await remove_container(self.docker, name)


__all__ = ["DEFAULT_IMAGE", "DockerDraftSandbox", "LABEL"]
