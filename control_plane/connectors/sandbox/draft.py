"""The ``DraftSandbox`` socket (phase 2 seam): code with no network at all and
ONE host-mediated JSON channel.

``Sandbox`` (``base.py``) runs a script and answers text: it has no channel to
the host and no network guarantee, so it only suits pure-compute tools. A tool
that must reach another system runs here instead: the code has no network (not
even to an allowlisted host); its only way out is ``io.request(...)``, which
the sandbox serialises as one JSON line on stdout. The host's ``Mediator``
picks the single allowed origin, adds the credential, scrubs the reply and
refuses redirects. The model and the tool never see a secret.

The contract lives here; ``stdio_draft.py`` is the host side of the channel and
``docker_draft.py`` the container adapter (``--network none``, read-only root,
non-root user, dropped capabilities, tmpfs work dir, memory/cpu/pids limits).
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Literal, Mapping, Optional


@dataclasses.dataclass(frozen=True)
class IoRequest:
    """One request the tool asks the host to make. Paths only (no URLs)."""

    method: str
    path: str
    query: Mapping[str, str] = dataclasses.field(default_factory=dict)
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    body: Any = None
    #: The declared host to reach; empty when the tool declares exactly one.
    host: str = ""


@dataclasses.dataclass(frozen=True)
class IoResponse:
    """``status`` 0 means the host did not make the request (refused or failed
    before sending). ``outcome`` is a write's outcome when it was one."""

    status: int
    body: Any = None
    outcome: str = ""


Mediator = Callable[[IoRequest, Mapping[str, Any]], Awaitable[IoResponse]]


@dataclasses.dataclass(frozen=True)
class DraftRunResult:
    ok: bool
    output: Any = None
    error: str = ""
    timed_out: bool = False
    requests: tuple[IoRequest, ...] = ()
    stderr: str = ""
    duration_ms: int = 0


class DraftSandbox(ABC):
    """Runs tool files with a mediated channel instead of a network."""

    @abstractmethod
    async def run(
        self,
        *,
        mode: Literal["describe", "test", "invoke"],
        files: Mapping[str, str],
        operation: Optional[str],
        args: Any,
        mediate: Mediator,
        timeout_s: float,
        max_requests: int,
        ctx: Optional[Mapping[str, Any]] = None,
    ) -> DraftRunResult: ...


__all__ = ["DraftRunResult", "DraftSandbox", "IoRequest", "IoResponse", "Mediator"]
