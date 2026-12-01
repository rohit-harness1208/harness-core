"""Re-run a recorded scenario with a candidate prompt or model, and diff.

A scenario is a finished run from the log: the user's request and what each
tool said back (arguments and outputs, captured when learning traces runs).
``ReplayRunner`` re-executes the request under a candidate variant with the
recorded tools served by ``RecordedTool`` (a call the recording never made is
a MISS, reported, never invented), then ``diff_outcomes`` compares the two
runs. (A small port of harness-next's replay lab: a regression check for prompt
and model changes against what really happened.)

Comparison is per causal thread, not flat order: concurrent tool calls
interleave differently run to run, so calls are compared as per-tool multisets
(harness-next trap 21).
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.adaptive.learning.domain.digest import RunDigest
from control_plane.agent.tools.base import BaseTool
from control_plane.agent.tools.spec import ToolSpec


@dataclasses.dataclass(frozen=True)
class RecordedCall:
    tool: str
    args: Mapping[str, Any]
    output: str
    ok: bool


@dataclasses.dataclass(frozen=True)
class Scenario:
    run_id: str
    request: str
    calls: tuple[RecordedCall, ...]
    answer: str
    rounds: int

    @classmethod
    def from_digest(
        cls, run: RunDigest, *, skip_tools: Sequence[str] = ("tool", "skill")
    ) -> Scenario:
        """The scenario of a finished run. The meta-tools are skipped: they
        are the harness, not the world being replayed."""
        calls = tuple(
            RecordedCall(s.tool, s.args or {}, s.text, bool(s.ok))
            for s in run.steps
            if s.tool not in set(skip_tools) and s.args is not None
        )
        return cls(run.run_id, run.request, calls, run.answer, run.rounds)

    @property
    def tools(self) -> list[str]:
        return sorted({c.tool for c in self.calls})


def args_key(args: Mapping[str, Any]) -> str:
    try:
        return canonical_json(dict(args))
    except (TypeError, ValueError):
        return repr(sorted(args.items()))


class RecordedTool(BaseTool):
    """Serves the recorded outputs of one tool. The same arguments recorded
    several times are served in order, then the last repeats."""

    def __init__(
        self, name: str, calls: Sequence[RecordedCall], misses: list[str]
    ) -> None:
        self.name = name
        self.spec = ToolSpec(
            name,
            f"Recorded tool {name} (replay).",
            args_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": True,
            },
        )
        self._served: dict[str, list[RecordedCall]] = {}
        for call in calls:
            self._served.setdefault(args_key(call.args), []).append(call)
        self._cursor: Counter[str] = Counter()
        self._misses = misses

    async def run(self, args: dict[str, Any], config: Any = None) -> Any:
        clean = {k: v for k, v in args.items() if not str(k).startswith("_ctx_")}
        key = args_key(clean)
        queue = self._served.get(key)
        if not queue:
            self._misses.append(f"{self.name}({key[:120]})")
            body = {
                "ok": False,
                "error": {
                    "code": "no_recording",
                    "message": "the replay has no recorded answer for these arguments",
                },
            }
            return {"context": json.dumps(body), "extra_kwargs": {}}
        index = min(self._cursor[key], len(queue) - 1)
        self._cursor[key] += 1
        return {"context": queue[index].output, "extra_kwargs": {}}


def recorded_tools(scenario: Scenario) -> tuple[list[BaseTool], list[str]]:
    """The scenario's world as tools, and the list that collects misses."""
    misses: list[str] = []
    by_tool: dict[str, list[RecordedCall]] = {}
    for call in scenario.calls:
        by_tool.setdefault(call.tool, []).append(call)
    return [RecordedTool(n, c, misses) for n, c in sorted(by_tool.items())], misses


@dataclasses.dataclass(frozen=True)
class Variant:
    """What changes: a name and whatever the turn runner needs (prompt, model)."""

    name: str
    prompt: Any = None
    model: Any = None


@dataclasses.dataclass(frozen=True)
class Outcome:
    variant: str
    answer: str
    rounds: int
    calls: tuple[tuple[str, str], ...]  # (tool, args_key) of the base tools
    misses: tuple[str, ...] = ()
    error: str = ""
    tokens: int = 0


#: Runs the request under ``variant`` with ``tools``; returns the outcome
#: (answer, rounds, the calls the base tools served). Injected: a scripted
#: loop in tests, the real adaptive loop in live replays.
TurnRunner = Callable[[Scenario, Variant, Sequence[BaseTool]], Awaitable[Outcome]]
#: Optional semantic comparison of two answers (a model judge).
AnswerJudge = Callable[[str, str, str], Awaitable[bool]]


@dataclasses.dataclass(frozen=True)
class Diff:
    same_calls: bool
    #: per tool: (only in a, only in b) argument keys
    thread_diffs: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]]
    same_answer: bool
    rounds: tuple[int, int]
    misses_b: tuple[str, ...]

    @property
    def identical(self) -> bool:
        return self.same_calls and self.same_answer

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


async def diff_outcomes(
    a: Outcome, b: Outcome, request: str = "", judge: Optional[AnswerJudge] = None
) -> Diff:
    threads: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    tools = {t for t, _ in a.calls} | {t for t, _ in b.calls}
    for tool in sorted(tools):
        ca = Counter(k for t, k in a.calls if t == tool)
        cb = Counter(k for t, k in b.calls if t == tool)
        only_a, only_b = (
            tuple(sorted((ca - cb).elements())),
            tuple(sorted((cb - ca).elements())),
        )
        if only_a or only_b:
            threads[tool] = (only_a, only_b)
    same_answer = _norm(a.answer) == _norm(b.answer)
    if not same_answer and judge is not None:
        same_answer = await judge(request, a.answer, b.answer)
    return Diff(not threads, threads, same_answer, (a.rounds, b.rounds), b.misses)


class ReplayRunner:
    def __init__(
        self, run_turn: TurnRunner, judge: Optional[AnswerJudge] = None
    ) -> None:
        self.run_turn = run_turn
        self.judge = judge

    async def replay(self, scenario: Scenario, variant: Variant) -> Outcome:
        tools, misses = recorded_tools(scenario)
        outcome = await self.run_turn(scenario, variant, tools)
        return dataclasses.replace(outcome, variant=variant.name, misses=tuple(misses))

    async def compare(
        self, scenario: Scenario, baseline: Variant, candidate: Variant
    ) -> tuple[Outcome, Outcome, Diff]:
        """Replay under both variants (same recorded world) and diff them."""
        a = await self.replay(scenario, baseline)
        b = await self.replay(scenario, candidate)
        return a, b, await diff_outcomes(a, b, scenario.request, self.judge)


__all__ = [
    "AnswerJudge",
    "Diff",
    "Outcome",
    "RecordedCall",
    "RecordedTool",
    "ReplayRunner",
    "Scenario",
    "TurnRunner",
    "Variant",
    "args_key",
    "diff_outcomes",
    "recorded_tools",
]
