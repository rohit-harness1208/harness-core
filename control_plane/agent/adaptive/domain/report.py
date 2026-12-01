"""Plain results: what the gate found and what an execution returned."""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional


@dataclasses.dataclass(frozen=True)
class Violation:
    """One thing wrong, with the fix. ``rule`` is a stable id."""

    rule: str
    message: str
    hint: str = ""
    line: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {"rule": self.rule, "message": self.message}
        if self.hint:
            body["hint"] = self.hint
        if self.line is not None:
            body["line"] = self.line
        return body

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Violation:
        return cls(
            data["rule"], data["message"], data.get("hint", ""), data.get("line")
        )


@dataclasses.dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest class

    name: str
    passed: bool
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {"name": self.name, "passed": self.passed}
        if self.message:
            body["message"] = self.message
        return body

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TestResult:
        return cls(data["name"], data["passed"], data.get("message", ""))


@dataclasses.dataclass(frozen=True)
class GateReport:
    """The gate's verdict on one version. ``stage`` is where it stopped:
    ``contract``, ``static``, ``policy``, ``tests`` or ``passed``."""

    passed: bool
    stage: str
    violations: tuple[Violation, ...] = ()
    tests: tuple[TestResult, ...] = ()

    @property
    def awaiting_approval(self) -> bool:
        """Everything but a person's approval passed (stage ``approval``)."""
        return self.stage == "approval" and not self.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "stage": self.stage,
            "violations": [v.to_dict() for v in self.violations],
            "tests": [t.to_dict() for t in self.tests],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GateReport:
        return cls(
            data["passed"],
            data["stage"],
            tuple(Violation.from_dict(v) for v in data.get("violations", ())),
            tuple(TestResult.from_dict(t) for t in data.get("tests", ())),
        )


@dataclasses.dataclass(frozen=True)
class Limits:
    """Per-call resource limits the executor enforces."""

    timeout_s: float = 10.0
    max_context_chars: int = 20_000
    max_extra_chars: int = 200_000
    max_stdout_chars: int = 4_000
    #: peak resident memory of one run (the harness watchdog enforces it)
    max_memory_mb: int = 256


@dataclasses.dataclass(frozen=True)
class ExecError:
    """Why a call failed. ``kind``: ``invalid_args``, ``exception``,
    ``timeout``, ``memory``, ``sandbox``, ``bad_output`` or ``policy``."""

    kind: str
    message: str
    line: Optional[int] = None
    hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {"kind": self.kind, "message": self.message}
        if self.line is not None:
            body["line"] = self.line
        if self.hint:
            body["hint"] = self.hint
        return body


@dataclasses.dataclass(frozen=True)
class ExecutionResult:
    """What one run of a tool version returned (or why it failed)."""

    ok: bool
    context: str = ""
    extra_kwargs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    error: Optional[ExecError] = None
    duration_ms: int = 0
    truncated: bool = False
    stdout: str = ""

    @classmethod
    def failure(cls, error: ExecError, duration_ms: int = 0) -> ExecutionResult:
        return cls(ok=False, error=error, duration_ms=duration_ms)


__all__ = [
    "ExecError",
    "ExecutionResult",
    "GateReport",
    "Limits",
    "TestResult",
    "Violation",
]
