"""Small, deterministic statistics (ported from harness-next ``evals/stats``).

Seeded: the same numbers always give the same interval, so a gate verdict is
reproducible and auditable.
"""

from __future__ import annotations

import math
import random
from typing import Sequence


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(
    values: Sequence[float],
    *,
    seed: int = 11,
    resamples: int = 2000,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean (paired deltas go in as
    values). A single value is its own interval; empty input gives (0, 0)."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)
    )
    lo = means[int((alpha / 2) * resamples)]
    hi = means[min(resamples - 1, int((1 - alpha / 2) * resamples))]
    return (lo, hi)


def wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a rate."""
    if trials <= 0:
        return (0.0, 1.0)
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _log_choose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_one_sided(a: int, n1: int, b: int, n2: int) -> float:
    """One-sided Fisher exact p-value: ``a`` of ``n1`` events with versus ``b``
    of ``n2`` without is at least this extreme by chance (hypergeometric tail)."""
    total, k = n1 + n2, a + b
    p = 0.0
    for x in range(a, min(n1, k) + 1):
        if k - x > n2 or k - x < 0:
            continue
        p += math.exp(
            _log_choose(n1, x) + _log_choose(n2, k - x) - _log_choose(total, k)
        )
    return min(1.0, p)


def _betacf(a: float, b: float, x: float) -> float:
    tiny, qab, qap, qam = 1e-30, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    """Student t distribution function (regularized incomplete beta)."""
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_quantile(p: float, df: float) -> float:
    """Inverse of ``t_cdf`` by bisection (0 < p < 1)."""
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def t_bounds(values: Sequence[float], alpha: float) -> tuple[float, float]:
    """One-sided ``1 - alpha`` confidence bounds ``(lower, upper)`` of the mean
    (Student t). Fewer than two values: no information, (-inf, inf)."""
    n = len(values)
    if n < 2:
        return (-math.inf, math.inf)
    m = mean(values)
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    half = t_quantile(1 - alpha, n - 1) * math.sqrt(var / n)
    return (m - half, m + half)


__all__ = [
    "bootstrap_ci",
    "fisher_one_sided",
    "mean",
    "t_bounds",
    "t_cdf",
    "t_quantile",
    "wilson",
]
