"""When is a skill stale? A sequential test over paired counterfactual savings.

One counterfactual (a single run with the skill against a single run without)
is noise: the same request takes +-2 rounds from run to run, so a rule on one
pair archived good skills. The unit here is a request: its saving is
``1 - rounds_with / rounds_without`` over repeated runs of both arms (the code
that collects them lives in the learner). A skill is judged on the mean saving
over requests, with one-sided Student-t bounds and a spent error budget:

- ARCHIVE when the upper bound of the mean saving is below ``min_saving`` (the
  skill demonstrably does not pay for itself). The look-wise alphas are spent
  so that the overall chance of archiving a skill whose true mean saving is at
  least ``min_saving`` stays at or below ``sum(alphas)`` (Bonferroni, a proven
  though conservative bound; the live rate is reported next to it).
- CONFIRMED when the lower bound of the mean saving is above ``min_saving``:
  counterfactual runs stop, they would only cost money.
- otherwise COLLECT: keep measuring, up to the last look; then nothing is
  decided from savings alone (no archive on a weak signal).
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

from control_plane.agent.adaptive.learning.domain.stats import mean, t_bounds


@dataclasses.dataclass(frozen=True)
class StaleRule:
    #: a skill must save at least this share of the model rounds
    min_saving: float = 0.20
    #: numbers of requests at which the verdict is looked at, and the error
    #: spent at each look (false-archive total = sum)
    looks: tuple[int, ...] = (5, 8, 12)
    alphas: tuple[float, ...] = (0.005, 0.005, 0.01)
    #: the confirm side uses one alpha at every look
    confirm_alpha: float = 0.05

    def __post_init__(self) -> None:
        if len(self.looks) != len(self.alphas):
            raise ValueError("one alpha per look")

    @property
    def false_archive_bound(self) -> float:
        return sum(self.alphas)


@dataclasses.dataclass(frozen=True)
class StaleVerdict:
    action: str  # archive | confirmed | collect
    n: int
    mean: float
    lower: float
    upper: float

    def text(self) -> str:
        return (
            f"saving {self.mean:+.0%} of rounds over {self.n} requests "
            f"(upper bound {self.upper:+.0%})"
        )


def stale_verdict(
    savings: Sequence[float], rule: StaleRule = StaleRule()
) -> StaleVerdict:
    """The verdict is a function of the prefix at each look (never of the
    in-between sample sizes), so the spent alphas are the real error budget
    however the observations arrive (one at a time or in a batch)."""
    n = len(savings)
    shown = (mean(savings), float("-inf"), float("inf"))
    action = "collect"
    for k, alpha in zip(rule.looks, rule.alphas):
        if n < k:
            break
        prefix = savings[:k]
        lower, upper = t_bounds(prefix, alpha)
        low_c, _ = t_bounds(prefix, rule.confirm_alpha)
        shown = (mean(prefix), low_c, upper)
        if upper < rule.min_saving:
            action = "archive"
            break
        if low_c > rule.min_saving:
            action = "confirmed"
            break
    return StaleVerdict(action, n, *shown)


__all__ = ["StaleRule", "StaleVerdict", "stale_verdict"]
