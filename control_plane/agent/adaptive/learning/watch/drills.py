"""Injected-fault drills: does the watchdog notice what it is supposed to?

A drill wraps the tool's executor so the tool starts misbehaving in a known
way (a field renamed, results empty, slow, failing, intermittently failing)
and runs watchdog cycles. What is recorded, per tool and fault:

- detection (the expected signal kind was raised),
- time to detect, in cycles (and in virtual seconds at the cycle interval),
- the false-positive rate: signals raised over idle cycles with NO fault
  (before the fault, and the intermittent fault which is NOT drift must not
  raise a confirmed signal).

A tool whose drill misses a fault is FLAGGED: a watchdog that cannot see a
failure mode of that tool is itself unsafe to rely on.

Faults are applied at the executor, so no tool code changes; they simulate
what the tool's inputs would look like after an upstream change.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.events import Actor, Event
from control_plane.agent.adaptive.domain.report import (
    ExecError,
    ExecutionResult,
    Limits,
)
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.learning.domain.events import WatchDrillEvent
from control_plane.agent.adaptive.learning.domain.watch import shape_of
from control_plane.agent.adaptive.learning.watch.engine import WATCHER, ToolWatch
from control_plane.agent.adaptive.ports import ToolExecutor


@dataclasses.dataclass(frozen=True)
class Fault:
    kind: str  # rename_field | return_empty | slow | fail | blip
    #: the signal kind a correct watchdog raises ("" = must raise nothing)
    expects: str
    field: str = ""  # rename_field: the key to rename (first one found if empty)
    ms: int = 5_000  # slow
    cycles: int = 1  # blip: how many cycles the fault lasts

    @property
    def name(self) -> str:
        return self.kind


DEFAULT_FAULTS = (
    Fault("rename_field", "shape_drift"),
    Fault("return_empty", "empty_results"),
    Fault("slow", "latency"),
    Fault("fail", "failure_rate"),
    Fault("blip", ""),
)


def _rename_first_key(value: Any, field: str) -> tuple[Any, bool]:
    """Rename one key (``field``, else the first top-level key) as an upstream
    change would; looks inside the first element of arrays."""
    if isinstance(value, dict):
        target = (
            field
            if field in value
            else (next(iter(value), None) if not field else None)
        )
        if target is not None:
            return {
                (f"{k}_v2" if k == target else k): v for k, v in value.items()
            }, True
        for key, item in value.items():
            new, done = _rename_first_key(item, field)
            if done:
                return {**value, key: new}, True
    if isinstance(value, list) and value:
        new, done = _rename_first_key(value[0], field)
        if done:
            return [new, *value[1:]], True
    return value, False


class FaultInjectingExecutor(ToolExecutor):
    """Wraps an executor and degrades its results while ``fault`` is set."""

    def __init__(self, inner: ToolExecutor) -> None:
        self.inner = inner
        self.fault: Optional[Fault] = None

    async def execute(
        self,
        version: ToolVersion,
        args: Mapping[str, Any],
        ctx: Mapping[str, Any],
        limits: Limits,
    ) -> ExecutionResult:
        result = await self.inner.execute(version, args, ctx, limits)
        fault = self.fault
        if fault is None or not result.ok:
            return result
        if fault.kind in ("fail", "blip"):
            return ExecutionResult.failure(
                ExecError("exception", "injected fault: upstream rejected the call"),
                result.duration_ms,
            )
        if fault.kind == "slow":
            return dataclasses.replace(
                result, duration_ms=result.duration_ms + fault.ms
            )
        if fault.kind == "return_empty":
            shape = shape_of(result.context)
            empty = (
                "[]" if shape and shape.get("$") == "array" else ("{}" if shape else "")
            )
            return dataclasses.replace(result, context=empty)
        if fault.kind == "rename_field":
            try:
                value = json.loads(result.context)
            except ValueError:
                return result  # a plain-text tool has no field to rename
            renamed, done = _rename_first_key(value, fault.field)
            if not done:
                return result
            return dataclasses.replace(result, context=json.dumps(renamed))
        return result


@dataclasses.dataclass
class FaultOutcome:
    fault: str
    applicable: bool = True
    detected: bool = False
    #: the signal kind that names this fault (rename -> shape_drift, ...) was raised
    detected_exact: bool = False
    cycles_to_detect: Optional[int] = None
    virtual_seconds: Optional[int] = None
    signals: list[str] = dataclasses.field(default_factory=list)
    false_confirmed: int = 0  # confirmed signals when none should be


@dataclasses.dataclass
class DrillReport:
    tool: str
    idle_cycles: int
    idle_false_positives: int
    outcomes: list[FaultOutcome]

    @property
    def applicable(self) -> list[FaultOutcome]:
        return [o for o in self.outcomes if o.applicable and o.fault != "blip"]

    @property
    def detection_rate(self) -> float:
        rows = self.applicable
        return sum(o.detected for o in rows) / len(rows) if rows else 1.0

    @property
    def passed(self) -> bool:
        blips = [o for o in self.outcomes if o.fault == "blip"]
        return (
            all(o.detected for o in self.applicable)
            and self.idle_false_positives == 0
            and all(o.false_confirmed == 0 for o in blips)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "idle_cycles": self.idle_cycles,
            "idle_false_positives": self.idle_false_positives,
            "detection_rate": self.detection_rate,
            "outcomes": [dataclasses.asdict(o) for o in self.outcomes],
        }


async def _applicable(
    watch: ToolWatch,
    scope: Scope,
    version: ToolVersion,
    fault: Fault,
    faulty: FaultInjectingExecutor,
) -> bool:
    """A rename needs a JSON object output to rename a field of."""
    if fault.kind != "rename_field":
        return True
    args = watch.probe_args(version, [])
    if not args:
        return False
    result = await faulty.inner.execute(version, args[0], {}, watch.limits)
    return bool(result.ok and shape_of(result.context))


async def run_drill(
    watch: ToolWatch,
    faulty: FaultInjectingExecutor,
    scope: Scope,
    tool: str,
    *,
    faults: Sequence[Fault] = DEFAULT_FAULTS,
    idle_cycles: int = 4,
    max_cycles: int = 6,
    cycle_interval_s: int = 300,
    record: bool = True,
) -> DrillReport:
    """Run every fault against ``tool`` (``watch`` must use ``faulty`` as its
    executor). Each fault starts from a fresh baseline learned with no fault."""
    snapshot = await watch.store.load(scope)
    record_ = snapshot.records.get(tool)
    version = record_.active if record_ else None
    if version is None:
        return DrillReport(tool, 0, 0, [])
    idle_fp = 0
    idle_total = 0
    outcomes: list[FaultOutcome] = []
    for fault in faults:
        faulty.fault = None
        watch.reset(scope, tool)
        # baseline, then idle cycles: nothing may be signalled on a healthy tool
        await watch.cycle(scope, tool)
        for _ in range(idle_cycles):
            report = await watch.cycle(scope, tool)
            idle_total += 1
            idle_fp += 1 if report.status == "signalled" or report.pending else 0
        outcome = FaultOutcome(fault.name)
        if not await _applicable(watch, scope, version, fault, faulty):
            outcome.applicable = False
            outcomes.append(outcome)
            continue
        faulty.fault = fault
        for cycle in range(1, max_cycles + 1):
            if fault.kind == "blip" and cycle > fault.cycles:
                faulty.fault = None  # a transient: it goes away on its own
            report = await watch.cycle(scope, tool)
            kinds = [s.kind for s in report.signals]
            outcome.signals = sorted(set(outcome.signals) | set(kinds))
            if fault.expects == "":
                outcome.false_confirmed += 1 if report.status == "signalled" else 0
                continue
            raised = {s.kind for s in report.signals}
            if report.status in ("signalled", "unchanged") and raised:
                outcome.detected_exact = (
                    outcome.detected_exact or fault.expects in raised
                )
                outcome.detected = True
                outcome.cycles_to_detect = cycle
                outcome.virtual_seconds = cycle * cycle_interval_s
                break
        faulty.fault = None
        outcomes.append(outcome)
    report = DrillReport(tool, idle_total, idle_fp, outcomes)
    if record:
        watch.reset(scope, tool)
        flagged = not report.passed
        if flagged:
            watch.flagged[(scope.key, tool)] = "failed its fault drill"
        await watch.store.append(
            scope,
            [
                Event(
                    watch.ids.new_id(),
                    WatchDrillEvent(
                        tool=tool,
                        hash=version.hash,
                        results=report.to_dict(),
                        passed=report.passed,
                        flagged=flagged,
                    ),
                )
            ],
            actor=Actor(WATCHER),
        )
    return report


__all__ = [
    "DEFAULT_FAULTS",
    "DrillReport",
    "Fault",
    "FaultInjectingExecutor",
    "FaultOutcome",
    "run_drill",
]
