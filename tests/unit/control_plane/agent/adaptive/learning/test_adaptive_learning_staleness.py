"""The stale-skill rule: sequential test over paired savings, false-archive bound."""

import random

import pytest

from control_plane.agent.adaptive.learning.domain.staleness import (
    StaleRule,
    stale_verdict,
)
from control_plane.agent.adaptive.learning.domain.stats import (
    t_bounds,
    t_cdf,
    t_quantile,
)


def test_t_quantile_matches_tables():
    assert t_quantile(0.975, 10) == pytest.approx(2.228, abs=1e-3)
    assert t_quantile(0.995, 4) == pytest.approx(4.604, abs=1e-3)
    assert t_cdf(0.0, 7) == pytest.approx(0.5)
    assert t_quantile(0.95, 1000) == pytest.approx(1.646, abs=2e-3)


def test_t_bounds_need_two_values():
    assert t_bounds([0.3], 0.05)[1] == float("inf")
    lo, hi = t_bounds([0.1, 0.2, 0.3], 0.05)
    assert lo < 0.2 < hi


def test_too_few_requests_never_archive():
    assert stale_verdict([0.0] * 4).action == "collect"


def test_clear_no_saving_archives_at_the_first_look():
    v = stale_verdict([0.0, 0.02, -0.03, 0.01, 0.0])
    assert v.action == "archive" and v.n == 5


def test_clear_saving_is_confirmed():
    v = stale_verdict([0.45, 0.5, 0.4, 0.55, 0.5])
    assert v.action == "confirmed"


def test_a_noisy_middle_keeps_collecting_and_never_archives_on_weak_signal():
    v = stale_verdict([0.5, -0.4, 0.3, -0.2, 0.4])
    assert v.action == "collect"


def test_look_wise_prefix_not_in_between_sizes():
    # the verdict of 7 observations equals the verdict of its first 5 (look 1)
    data = [0.0, 0.01, -0.02, 0.0, 0.02, 0.9, 0.9]
    assert stale_verdict(data).action == stale_verdict(data[:5]).action


def test_false_archive_rate_stays_under_the_alpha_budget():
    """Skills whose TRUE mean saving equals the bar (the worst case for a false
    archive): the share archived must stay under sum(alphas) = 2% (plus noise)."""
    rule = StaleRule()
    rng = random.Random(5)
    trials, archived = 4000, 0
    for _ in range(trials):
        data = [max(-1.0, min(1.0, rng.gauss(rule.min_saving, 0.3))) for _ in range(12)]
        archived += stale_verdict(data, rule).action == "archive"
    assert archived / trials <= rule.false_archive_bound + 0.01
    assert rule.false_archive_bound == pytest.approx(0.02)


def test_a_good_skill_is_not_archived_and_a_stale_one_is():
    rule = StaleRule()
    rng = random.Random(9)
    good = stale = 0
    for _ in range(500):
        g = [max(-1, min(1, rng.gauss(0.4, 0.2))) for _ in range(12)]
        s_ = [max(-1, min(1, rng.gauss(0.0, 0.15))) for _ in range(12)]
        good += stale_verdict(g, rule).action == "archive"
        stale += stale_verdict(s_, rule).action == "archive"
    assert good <= 3
    assert stale >= 350
