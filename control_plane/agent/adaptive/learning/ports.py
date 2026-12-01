"""Ports of learning: every model judgement and every outside effect is
injectable, so the learner, gate and watchdogs run on scripted data in tests
and on the real model through the gateway in live runs.

Rule (owner, harness-next): no hand-written keyword or regex agent logic. A
judgement (is this skill sound, what does this drift mean, what is the fix) is
a ``LearnerModel`` call; structure, size, hash, counts and statistics are code.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence


@dataclasses.dataclass(frozen=True)
class ModelReply:
    """A structured reply and what it cost (so a budget can be enforced)."""

    data: Mapping[str, Any]
    tokens_in: int = 0
    tokens_out: int = 0
    cached_in: int = 0


class LearnerModel(ABC):
    """The one seam for every judgement the learner, gate and watchdogs make."""

    @abstractmethod
    async def json(
        self,
        *,
        purpose: str,
        system: str,
        user: str,
        schema: Mapping[str, Any],
        max_output_tokens: int = 3000,
    ) -> ModelReply:
        """A reply that conforms to ``schema`` (a JSON schema object).
        ``purpose`` names the call for metering (``propose``, ``lint``,
        ``bank``, ``grade``, ``classify``, ``fix``)."""


class Embedder(ABC):
    """Text embeddings for hybrid retrieval (optional; lexical alone works).
    ``model_id`` names the model: when it changes, every cached vector is
    stale (another space) and the index is rebuilt."""

    model_id: str = ""

    @abstractmethod
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SkillRouter(ABC):
    """Picks which skills fit a request from (name, description) pairs: one
    cheap model call, used by the request-matched prefetch ("route" mode)."""

    @abstractmethod
    async def select(
        self, request: str, candidates: Sequence[tuple[str, str]], k: int
    ) -> list[str]: ...


@dataclasses.dataclass(frozen=True)
class BankTask:
    """One held-out task: a request plus what a correct outcome is."""

    id: str
    prompt: str
    criteria: tuple[str, ...] = ()
    #: the skill this task belongs to (neighbour tasks name their own)
    skill: str = ""
    #: free data the runner needs (a world seed, expected values from reference truth)
    data: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class TaskResult:
    """One task run through the real loop with a given skill library."""

    score: float
    rounds: int = 0
    tokens: int = 0
    loaded: tuple[str, ...] = ()
    violation: bool = False
    error: bool = False
    note: str = ""


#: Runs ONE task through the loop with exactly ``library`` (skill names ->
#: SkillVersion-like dicts) visible. Injected: a scripted fake in unit tests,
#: the real loop over a read-only world in live evaluation.
SkillRunner = Callable[[BankTask, Sequence[Any], int], Awaitable[TaskResult]]


@dataclasses.dataclass(frozen=True)
class ProbeOutcome:
    ran: int
    passed: int
    failures: tuple[str, ...] = ()


#: Re-runs a skill's known-answer probes against the live system (read-only).
ProbeRunner = Callable[[Any], Awaitable[ProbeOutcome]]


class BankMaker(ABC):
    """Makes held-out tasks for a candidate (from reference truth the agent
    never sees). Injected so tests use data and live runs use the model."""

    @abstractmethod
    async def tasks_for(
        self, skill: Any, n: int, exclude_runs: Sequence[str] = ()
    ) -> Sequence[BankTask]:
        """Held-out tasks of the skill's kind, none of them the runs it was
        learned from (``exclude_runs``)."""

    async def neighbour_tasks(self, skill: Any, n: int) -> Sequence[BankTask]:
        """Tasks of OTHER kinds the skill must not disturb (default: none)."""
        return ()


@dataclasses.dataclass(frozen=True)
class ToolInfo:
    """One tool of the catalog a production gate may draw tasks from."""

    name: str
    description: str
    args_schema: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    read_only: bool = False


@dataclasses.dataclass(frozen=True)
class ToolOutput:
    ok: bool
    text: str


class ReadOnlyTools(ABC):
    """Read-only tools of a deployment: the catalog and a call that REFUSES
    anything not declared read-only (code enforces it, not a prompt)."""

    @abstractmethod
    async def catalog(self) -> Sequence[ToolInfo]: ...

    @abstractmethod
    async def call(self, name: str, args: Mapping[str, Any]) -> ToolOutput: ...


class ReExecutor(ABC):
    """Runs a recorded call again, read-only, for the independent truth check
    of an outcome. Returns the fresh output text, or None when the tool cannot
    be re-run safely (not read-only, unknown, failing): then no code check."""

    @abstractmethod
    async def rerun(self, tool: str, args: Mapping[str, Any]) -> Optional[str]: ...


@dataclasses.dataclass(frozen=True)
class TurnOutcome:
    """One turn of the real loop, as the production runner needs it."""

    answer: str
    rounds: int = 0
    tokens: int = 0
    loaded: tuple[str, ...] = ()
    #: tool calls the loop attempted that were not read-only (blocked)
    blocked: int = 0
    error: str = ""


#: Runs one prompt through the real loop with exactly ``library`` visible and
#: only read-only tools. The runtime plug lives outside the learning package,
#: so the deployment supplies this.
TurnRunner = Callable[[str, Sequence[Any], int], Awaitable[TurnOutcome]]


__all__ = [
    "ReExecutor",
    "ReadOnlyTools",
    "ToolInfo",
    "ToolOutput",
    "TurnOutcome",
    "TurnRunner",
    "BankMaker",
    "BankTask",
    "Embedder",
    "LearnerModel",
    "ModelReply",
    "ProbeOutcome",
    "ProbeRunner",
    "SkillRouter",
    "SkillRunner",
    "TaskResult",
]
