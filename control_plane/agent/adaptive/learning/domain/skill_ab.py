"""A/B serving of two versions of one skill: events, assignment, verdict (pure).

An experiment serves version B of a skill to a share of runs while everyone else
keeps the active version A. Everything that decides anything is code:

- ``assign``: arm = hash(experiment, unit). The unit is the user (sticky: a user
  stays in one arm across runs) or the run. Same inputs, same arm, always.
- ``analyze``: per-arm n, success rate (Wilson interval), the difference B - A
  with a Newcombe interval, one-sided Fisher p both ways, latency and error rate.
- ``decide``: guardrails first (B clearly worse on success, latency or errors
  stops the experiment), then ``promote_b`` / ``keep_a`` / ``no_difference`` /
  ``continue`` from the evidence. No model judges anything.

The fold reads three event types from the scope's log (experiment lifecycle,
exposures, trial results) plus ``skill_outcome`` events of the experiment's own
versions, so a result is attributed to the arm by the hash that was in context.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Any, ClassVar, Iterable, Mapping, Optional

from control_plane.agent.adaptive.domain.events import (
    Envelope,
    EventBody,
    register_event_type,
)
from control_plane.agent.adaptive.learning.domain.events import SkillOutcomeEvent
from control_plane.agent.adaptive.learning.domain.stats import (
    fisher_one_sided,
    wilson,
)

STICKY = ("user", "run")


@dataclasses.dataclass(frozen=True)
class SkillExperimentEvent(EventBody):
    """``started`` then one of ``stopped`` (a guardrail or a person) or
    ``decided`` (the code's verdict). Carries what a reviewer needs."""

    TYPE: ClassVar[str] = "skill_experiment"
    experiment: str = ""
    skill: str = ""
    a_version: int = 0
    a_hash: str = ""
    b_version: int = 0
    b_hash: str = ""
    split_b: float = 0.5
    sticky: str = "user"
    state: str = "started"
    by: str = ""
    reason: str = ""
    guardrails: Optional[dict] = None
    winner: str = ""
    report: Optional[dict] = None


@dataclasses.dataclass(frozen=True)
class SkillExposureEvent(EventBody):
    """A run was assigned an arm (written once per run and experiment). The
    user is a hash, never the id."""

    TYPE: ClassVar[str] = "skill_exposure"
    experiment: str = ""
    skill: str = ""
    arm: str = ""
    hash: str = ""
    run_id: str = ""
    unit: str = ""
    user_hash: str = ""


@dataclasses.dataclass(frozen=True)
class SkillTrialEvent(EventBody):
    """What happened in an exposed run, as measured by code (a graded result,
    latency, an error). The last one per run wins."""

    TYPE: ClassVar[str] = "skill_trial"
    experiment: str = ""
    run_id: str = ""
    arm: str = ""
    success: bool = True
    ms: int = 0
    error: bool = False
    note: str = ""


for _cls in (SkillExperimentEvent, SkillExposureEvent, SkillTrialEvent):
    register_event_type(_cls)

AB_EVENT_TYPES = frozenset(
    {SkillExperimentEvent.TYPE, SkillExposureEvent.TYPE, SkillTrialEvent.TYPE}
)


# ---------- assignment ----------


def assign(experiment: str, unit: str, split_b: float) -> str:
    """``"a"`` or ``"b"``: stable and uniform in ``unit``."""
    digest = hashlib.sha256(f"{experiment}:{unit}".encode()).digest()
    return "b" if int.from_bytes(digest[:8], "big") / 2**64 < split_b else "a"


def user_hash(experiment: str, user: str) -> str:
    return hashlib.sha256(f"u:{experiment}:{user}".encode()).hexdigest()[:16]


# ---------- guardrails and statistics ----------


@dataclasses.dataclass(frozen=True)
class AbGuardrails:
    #: each arm needs this many measured runs before a winner is declared
    min_samples: int = 20
    #: after this many per arm without a winner: "no difference"
    max_samples: int = 200
    alpha: float = 0.05
    #: guardrails look once both arms have this many measured runs
    guard_min_samples: int = 8
    max_success_drop: float = 0.15
    #: a harmful drop must also be this unlikely by chance (one-sided Fisher).
    #: The guardrails look after every result: peeking at 0.10 stopped 18% of
    #: identical variants in simulation, at 0.02 it is 3% (a test pins this)
    guard_alpha: float = 0.02
    max_latency_ratio: float = 2.0
    max_error_increase: float = 0.15

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> AbGuardrails:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in (data or {}).items() if k in names})


@dataclasses.dataclass(frozen=True)
class ArmStats:
    n: int = 0
    ok: int = 0
    errors: int = 0
    ms: tuple[int, ...] = ()
    exposed: int = 0

    @property
    def rate(self) -> float:
        return self.ok / self.n if self.n else 0.0

    @property
    def error_rate(self) -> float:
        return self.errors / self.n if self.n else 0.0

    @property
    def median_ms(self) -> float:
        values = sorted(self.ms)
        if not values:
            return 0.0
        mid = len(values) // 2
        return (
            float(values[mid])
            if len(values) % 2
            else (values[mid - 1] + values[mid]) / 2
        )

    def to_dict(self) -> dict:
        lo, hi = wilson(self.ok, self.n)
        return {
            "n": self.n,
            "ok": self.ok,
            "rate": round(self.rate, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "errors": self.errors,
            "median_ms": self.median_ms,
            "exposed": self.exposed,
        }


def newcombe_diff(
    ok_b: int, n_b: int, ok_a: int, n_a: int, z: float = 1.96
) -> tuple[float, float]:
    """Newcombe hybrid-score interval of the difference of two proportions
    (B - A). Wilson-based, sound at small n and at rates near 0 or 1."""
    if n_a == 0 or n_b == 0:
        return (-1.0, 1.0)
    pb, pa = ok_b / n_b, ok_a / n_a
    lb, ub = wilson(ok_b, n_b, z)
    la, ua = wilson(ok_a, n_a, z)
    lo = (pb - pa) - math.sqrt((pb - lb) ** 2 + (ua - pa) ** 2)
    hi = (pb - pa) + math.sqrt((ub - pb) ** 2 + (pa - la) ** 2)
    return (max(-1.0, lo), min(1.0, hi))


@dataclasses.dataclass(frozen=True)
class AbVerdict:
    #: continue | promote_b | keep_a | no_difference | stop_guardrail
    action: str
    reasons: tuple[str, ...] = ()
    delta: float = 0.0
    ci: tuple[float, float] = (-1.0, 1.0)
    p_b_better: float = 1.0
    p_a_better: float = 1.0

    @property
    def decided(self) -> bool:
        return self.action != "continue"

    @property
    def winner(self) -> str:
        return "b" if self.action == "promote_b" else ("a" if self.decided else "")


def report(a: ArmStats, b: ArmStats, verdict: AbVerdict) -> dict:
    return {
        "a": a.to_dict(),
        "b": b.to_dict(),
        "delta": round(verdict.delta, 4),
        "delta_ci95": [round(verdict.ci[0], 4), round(verdict.ci[1], 4)],
        "p_b_better": round(verdict.p_b_better, 5),
        "p_a_better": round(verdict.p_a_better, 5),
        "action": verdict.action,
        "reasons": list(verdict.reasons),
    }


def decide(a: ArmStats, b: ArmStats, guard: AbGuardrails = AbGuardrails()) -> AbVerdict:
    delta = b.rate - a.rate if a.n and b.n else 0.0
    ci = newcombe_diff(b.ok, b.n, a.ok, a.n)
    p_b = fisher_one_sided(b.ok, b.n, a.ok, a.n) if a.n and b.n else 1.0
    p_a = fisher_one_sided(a.ok, a.n, b.ok, b.n) if a.n and b.n else 1.0

    def out(action: str, *reasons: str) -> AbVerdict:
        return AbVerdict(action, tuple(reasons), delta, ci, p_b, p_a)

    if min(a.n, b.n) >= guard.guard_min_samples:
        harms = []
        if delta < -guard.max_success_drop and p_a < guard.guard_alpha:
            harms.append(
                f"B success {b.rate:.2f} is {-delta:.2f} below A {a.rate:.2f} "
                f"(limit {guard.max_success_drop}, p={p_a:.3f})"
            )
        if a.median_ms and b.median_ms > a.median_ms * guard.max_latency_ratio:
            harms.append(
                f"B median {b.median_ms:.0f} ms is over {guard.max_latency_ratio}x "
                f"A's {a.median_ms:.0f} ms"
            )
        more_errors = b.error_rate - a.error_rate
        if more_errors > guard.max_error_increase and (
            fisher_one_sided(b.errors, b.n, a.errors, a.n) < guard.guard_alpha
        ):
            harms.append(
                f"B error rate {b.error_rate:.2f} is {more_errors:.2f} above A's"
            )
        if harms:
            return out("stop_guardrail", *harms)
    if min(a.n, b.n) < guard.min_samples:
        return out("continue", "not enough measured runs yet")
    if p_b < guard.alpha:
        return out("promote_b", f"B better by {delta:+.2f}, p={p_b:.4f}")
    if p_a < guard.alpha:
        return out("keep_a", f"A better by {-delta:+.2f}, p={p_a:.4f}")
    if min(a.n, b.n) >= guard.max_samples:
        return out("no_difference", "no measurable difference at the cap")
    return out("continue", "no significant difference yet")


# ---------- the fold ----------


@dataclasses.dataclass
class Experiment:
    spec: SkillExperimentEvent
    state: str = "started"
    reason: str = ""
    winner: str = ""
    #: run_id -> arm (exposures)
    exposures: dict[str, str] = dataclasses.field(default_factory=dict)
    #: run_id -> (arm, success, ms, error)
    results: dict[str, tuple[str, bool, int, bool]] = dataclasses.field(
        default_factory=dict
    )

    @property
    def running(self) -> bool:
        return self.state == "started"

    def arms(self) -> tuple[ArmStats, ArmStats]:
        built = {}
        for arm in ("a", "b"):
            rows = [r for r in self.results.values() if r[0] == arm]
            built[arm] = ArmStats(
                n=len(rows),
                ok=sum(1 for r in rows if r[1]),
                errors=sum(1 for r in rows if r[3]),
                ms=tuple(r[2] for r in rows if r[2] > 0),
                exposed=sum(1 for v in self.exposures.values() if v == arm),
            )
        return built["a"], built["b"]


@dataclasses.dataclass
class AbFold:
    experiments: dict[str, Experiment] = dataclasses.field(default_factory=dict)
    #: version hash -> experiment ids that serve it (outcome attribution)
    by_hash: dict[str, list[str]] = dataclasses.field(default_factory=dict)

    def running_for(self, skill: str) -> Optional[Experiment]:
        for exp in self.experiments.values():
            if exp.running and exp.spec.skill == skill:
                return exp
        return None

    def apply(self, envelope: Envelope) -> None:
        body = envelope.body
        if isinstance(body, SkillExperimentEvent):
            exp = self.experiments.get(body.experiment)
            if exp is None:
                self.experiments[body.experiment] = Experiment(body)
                for h in (body.a_hash, body.b_hash):
                    self.by_hash.setdefault(h, []).append(body.experiment)
            else:
                exp.state, exp.reason, exp.winner = body.state, body.reason, body.winner
        elif isinstance(body, SkillExposureEvent):
            exp = self.experiments.get(body.experiment)
            if exp is not None:
                exp.exposures.setdefault(body.run_id, body.arm)
        elif isinstance(body, SkillTrialEvent):
            exp = self.experiments.get(body.experiment)
            if exp is not None:
                exp.results[body.run_id] = (
                    body.arm,
                    body.success,
                    body.ms,
                    body.error,
                )
        elif isinstance(body, SkillOutcomeEvent):
            # an outcome of the skill's own judging, attributed by the hash in
            # context; a measured trial for the same run takes precedence
            for eid in self.by_hash.get(body.hash, ()):
                exp = self.experiments[eid]
                if exp.spec.skill != body.skill or body.run_id in exp.results:
                    continue
                arm = "b" if body.hash == exp.spec.b_hash else "a"
                if exp.exposures.get(body.run_id, arm) == arm:
                    exp.results.setdefault(body.run_id, (arm, body.helpful, 0, False))


def fold_ab(envelopes: Iterable[Envelope]) -> AbFold:
    fold = AbFold()
    for envelope in envelopes:
        fold.apply(envelope)
    return fold


__all__ = [
    "AB_EVENT_TYPES",
    "AbFold",
    "AbGuardrails",
    "AbVerdict",
    "ArmStats",
    "Experiment",
    "STICKY",
    "SkillExperimentEvent",
    "SkillExposureEvent",
    "SkillTrialEvent",
    "assign",
    "decide",
    "fold_ab",
    "newcombe_diff",
    "report",
    "user_hash",
]
