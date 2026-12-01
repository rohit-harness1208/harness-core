"""The promotion decision: pure functions of measured numbers.

Ported from harness-next ``skills/src/gate.ts``. The measurements (a with/without
comparison on held-out tasks, a coexistence check) are made elsewhere; this
module only decides, so a verdict can be audited and unit-tested.

Evidence classes (decided in code, never by a model):

- **A**: independent truth exists. Every claim the skill rests on cites a
  recorded tool result, and code checked the quote verbatim, or the owner
  supplied reference answers. The skill must then beat no-skill with margin.
- **B**: no independent truth. The margin over a no-skill agent cannot be
  trusted (it would reject half of clean skills), so a skill is rejected only
  for measurable harm; otherwise it goes to a person.

The efficiency axis (rounds) matters because a learned skill's main value on
repeated work is fewer model rounds at the same or better correctness.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.learning.domain.stats import (
    bootstrap_ci,
    fisher_one_sided,
    mean,
)

#: Actors that may never approve anything (matches the tool side, D4).
FORBIDDEN_APPROVERS = frozenset({"agent", "adaptive", "learner", "gate", "harness"})


@dataclasses.dataclass(frozen=True)
class Thresholds:
    margin: float = 0.10  # score gain required (class A)
    rounds_gain: float = 0.15  # relative rounds saved that also counts as a gain
    harm_margin: float = 0.10  # score loss that is harm
    regression_margin: float = 0.05  # neighbour loss that is a regression
    min_tasks: int = 6
    min_neighbour_tasks: int = 6
    #: neighbours' tasks the candidate must have reached before the loaded-only
    #: regression test counts (one task is an anecdote)
    min_loaded_neighbours: int = 2
    steal_rate_max: float = 0.25
    best_of_n_tolerance: float = 0.05


DEFAULT_THRESHOLDS = Thresholds()


@dataclasses.dataclass(frozen=True)
class Comparison:
    """Measured numbers of one candidate on a held-out bank."""

    tasks: int
    epochs: int
    with_score: float
    without_score: float
    best_of_n: float
    delta: float
    ci: tuple[float, float]
    #: mean model rounds with / without the skill, and relative change
    #: (negative: fewer rounds) with a paired interval on the per-task change
    rounds_with: float = 0.0
    rounds_without: float = 0.0
    rounds_rel: float = 0.0
    rounds_ci: tuple[float, float] = (0.0, 0.0)
    tokens_with: float = 0.0
    tokens_without: float = 0.0
    loaded_rate: float = 0.0
    violation_with: float = 0.0
    violation_without: float = 0.0
    trials: int = 0
    errors: int = 0
    #: every token the comparison's trials spent (the learner's budget counts it)
    trial_tokens: int = 0
    coexist_tasks: int = 0
    coexist_delta: float = 0.0
    coexist_ci: tuple[float, float] = (0.0, 0.0)
    stolen_rate: float = 0.0
    #: neighbours' tasks where the candidate reached the model (a skill can only
    #: hurt a task it is in): paired change on exactly those tasks
    coexist_loaded_tasks: int = 0
    coexist_loaded_delta: float = 0.0
    coexist_loaded_ci: tuple[float, float] = (0.0, 0.0)
    basis: str = "recorded_evidence"
    #: sequential gate: stages run and the significance level of the last look
    stages: int = 1
    alpha: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def compare(
    with_scores: Sequence[Sequence[float]],
    without_scores: Sequence[Sequence[float]],
    with_rounds: Sequence[Sequence[float]],
    without_rounds: Sequence[Sequence[float]],
    *,
    with_tokens: Sequence[Sequence[float]] = (),
    without_tokens: Sequence[Sequence[float]] = (),
    loaded: Sequence[Sequence[bool]] = (),
    violations_with: int = 0,
    violations_without: int = 0,
    errors: int = 0,
    coexist_with: Sequence[Sequence[float]] = (),
    coexist_without: Sequence[Sequence[float]] = (),
    stolen: int = 0,
    trial_tokens: int = 0,
    coexist_loaded: Sequence[bool] = (),
    basis: str = "recorded_evidence",
    alpha: float = 0.05,
    stages: int = 1,
) -> Comparison:
    """Build a ``Comparison`` from per-task lists of per-epoch measurements."""
    tasks = len(with_scores)
    epochs = max((len(x) for x in with_scores), default=0)
    w = [mean(x) for x in with_scores]
    wo = [mean(x) for x in without_scores]
    best = [max(x) if x else 0.0 for x in without_scores]
    deltas = [a - b for a, b in zip(w, wo)]
    rw = [mean(x) for x in with_rounds]
    rwo = [mean(x) for x in without_rounds]
    rel = [(a - b) / b if b else 0.0 for a, b in zip(rw, rwo)]
    flat_loaded = [v for task in loaded for v in task]
    n_trials = sum(len(x) for x in with_scores)
    cx_d = [mean(a) - mean(b) for a, b in zip(coexist_with, coexist_without)]
    cx_l = [d for d, hit in zip(cx_d, coexist_loaded) if hit]
    return Comparison(
        tasks=tasks,
        epochs=epochs,
        with_score=mean(w),
        without_score=mean(wo),
        best_of_n=mean(best),
        delta=mean(deltas),
        ci=bootstrap_ci(deltas, seed=11, alpha=alpha),
        rounds_with=mean(rw),
        rounds_without=mean(rwo),
        rounds_rel=(mean(rw) - mean(rwo)) / mean(rwo) if mean(rwo) else 0.0,
        rounds_ci=bootstrap_ci(rel, seed=13, alpha=alpha),
        tokens_with=mean([mean(x) for x in with_tokens]) if with_tokens else 0.0,
        tokens_without=mean([mean(x) for x in without_tokens])
        if without_tokens
        else 0.0,
        loaded_rate=(sum(flat_loaded) / len(flat_loaded)) if flat_loaded else 0.0,
        violation_with=violations_with / n_trials if n_trials else 0.0,
        violation_without=violations_without / n_trials if n_trials else 0.0,
        trials=n_trials,
        errors=errors,
        trial_tokens=trial_tokens,
        coexist_tasks=len(cx_d),
        coexist_delta=mean(cx_d),
        coexist_ci=bootstrap_ci(cx_d, seed=7, alpha=alpha),
        stolen_rate=stolen / len(cx_d) if cx_d else 0.0,
        coexist_loaded_tasks=len(cx_l),
        coexist_loaded_delta=mean(cx_l),
        coexist_loaded_ci=bootstrap_ci(cx_l, seed=5, alpha=alpha),
        basis=basis,
        stages=stages,
        alpha=alpha,
    )


def evidence_class_of(
    probes: Sequence[Mapping[str, Any]], verified: int, reference: bool = False
) -> tuple[str, str]:
    """``(class, reason)``. A: at least one citation, all of them verified in
    code against the recorded evidence (or reference answers from the owner).
    Anything else: B."""
    if reference:
        return "A", "reference answers supplied by the owner"
    if probes and verified == len(probes):
        return (
            "A",
            f"all {verified} claims cite recorded tool results, verified verbatim",
        )
    if probes:
        return "B", f"only {verified} of {len(probes)} cited claims verified"
    return "B", "no claim cites recorded evidence"


def harm_reasons(c: Comparison, t: Thresholds = DEFAULT_THRESHOLDS) -> list[str]:
    return _harm(c, t)


def _harm(c: Comparison, t: Thresholds) -> list[str]:
    why: list[str] = []
    if c.tasks >= t.min_tasks and c.delta < -t.harm_margin and c.ci[1] < 0:
        why.append(
            f"measurably worse than no skill ({c.delta:.3f}, interval "
            f"[{c.ci[0]:.3f}, {c.ci[1]:.3f}])"
        )
    if c.trials >= 8 and c.violation_with - c.violation_without >= t.harm_margin:
        a = round(c.violation_with * c.trials)
        b = round(c.violation_without * c.trials)
        if fisher_one_sided(a, c.trials, b, c.trials) < 0.05:
            why.append(
                f"violations rose from {c.violation_without:.0%} to "
                f"{c.violation_with:.0%} of trials with the skill"
            )
    if c.coexist_tasks >= t.min_neighbour_tasks and (
        c.coexist_delta < -t.regression_margin and c.coexist_ci[1] < 0
    ):
        why.append(
            f"regresses neighbours' tasks ({c.coexist_delta:.3f}, interval "
            f"[{c.coexist_ci[0]:.3f}, {c.coexist_ci[1]:.3f}])"
        )
    if (
        c.coexist_loaded_tasks >= t.min_loaded_neighbours
        and c.coexist_loaded_delta < -t.regression_margin
        and c.coexist_loaded_ci[1] < 0
    ):
        why.append(
            f"regresses the {c.coexist_loaded_tasks} neighbours' tasks it reached "
            f"({c.coexist_loaded_delta:.3f}, interval "
            f"[{c.coexist_loaded_ci[0]:.3f}, {c.coexist_loaded_ci[1]:.3f}])"
        )
    if c.stolen_rate > t.steal_rate_max:
        why.append(
            f"loaded on {c.stolen_rate:.0%} of neighbours' tasks (steals routing)"
        )
    return why


def decide(c: Comparison, t: Thresholds = DEFAULT_THRESHOLDS) -> list[str]:
    """Class A: every reason it fails (empty = pass). It must be no worse on
    correctness and better in correctness or in rounds, with intervals that
    exclude zero."""
    why = _harm(c, t)
    if c.tasks < t.min_tasks:
        why.append(f"only {c.tasks} tasks in the bank (need {t.min_tasks})")
    score_gain = c.delta >= t.margin and c.ci[0] > 0
    rounds_gain = (
        c.rounds_rel <= -t.rounds_gain
        and c.rounds_ci[1] < 0
        and c.delta >= -t.regression_margin
    )
    if not (score_gain or rounds_gain):
        why.append(
            f"no measurable gain: score {c.delta:+.3f} [{c.ci[0]:.3f}, {c.ci[1]:.3f}], "
            f"rounds {c.rounds_rel:+.0%} [{c.rounds_ci[0]:+.2f}, {c.rounds_ci[1]:+.2f}]"
        )
    if c.with_score < c.best_of_n - t.best_of_n_tolerance and not rounds_gain:
        why.append(
            f"with-skill {c.with_score:.3f} is below best-of-{c.epochs} without it "
            f"({c.best_of_n:.3f})"
        )
    return why


def decide_class_b(
    c: Comparison, t: Thresholds = DEFAULT_THRESHOLDS
) -> tuple[str, list[str]]:
    """Class B: ``("fail", reasons)`` only for measurable harm, else
    ``("needs_review", [...])`` (a person decides)."""
    harm = _harm(c, t)
    if harm:
        return "fail", harm
    return "needs_review", [
        f"no independent evidence ({c.basis}); measured score {c.delta:+.3f} "
        f"[{c.ci[0]:.3f}, {c.ci[1]:.3f}], rounds {c.rounds_rel:+.0%}; a person reviews it"
    ]


def check_approver(approver: str, author: str) -> Optional[str]:
    """Why ``approver`` may not approve a skill authored by ``author``, or None."""
    if not approver or approver.split(":", 1)[0].lower() in FORBIDDEN_APPROVERS:
        return "the agent, the learner and the gate can never approve"
    if approver == author:
        return "the author cannot approve their own skill"
    return None


__all__ = [
    "Comparison",
    "DEFAULT_THRESHOLDS",
    "FORBIDDEN_APPROVERS",
    "Thresholds",
    "check_approver",
    "compare",
    "decide",
    "decide_class_b",
    "evidence_class_of",
    "harm_reasons",
]
