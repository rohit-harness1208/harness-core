"""A/B of two versions of one tool or skill, decided by code (pure).

Assignment is a hash of the experiment id and the unit (a run id), so a run
always sees one arm and the split holds. The verdict is a pure function of the
two arms' usage: a one-sided Fisher exact test on success, with guardrails that
stop the experiment early when B is clearly worse (success drop, slower p95,
heavier results) and a non-inferiority promotion when B is no worse but
clearly cheaper after the sample cap. Nothing here is judged by a model.
"""

from __future__ import annotations

import dataclasses
import hashlib
from math import comb
from typing import Optional

from control_plane.agent.adaptive.registry.domain.fold import Arm, percentile


@dataclasses.dataclass(frozen=True)
class Guardrails:
    #: arms need this many calls each before a winner is declared
    min_samples: int = 30
    #: after this many per arm without a winner the answer is "no difference"
    max_samples: int = 200
    alpha: float = 0.05
    #: guardrails look once B has this many calls
    guard_min_samples: int = 10
    max_success_drop: float = 0.15
    max_latency_ratio: float = 2.0
    max_size_ratio: float = 2.0
    #: at the cap, B is promoted when it is no worse (within this) and this much lighter
    noninferior_margin: float = 0.05
    min_size_saving: float = 0.2

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> Guardrails:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in (data or {}).items() if k in names})


def assign(experiment: str, unit: str, split_b: float) -> str:
    """``"a"`` or ``"b"`` for ``unit`` (stable, uniform)."""
    digest = hashlib.sha256(f"{experiment}:{unit}".encode()).digest()
    point = int.from_bytes(digest[:8], "big") / 2**64
    return "b" if point < split_b else "a"


def fisher_greater(ok_b: int, n_b: int, ok_a: int, n_a: int) -> float:
    """One-sided p-value that B's success rate exceeds A's (Fisher exact)."""
    total, ok = n_a + n_b, ok_a + ok_b
    if n_a == 0 or n_b == 0:
        return 1.0
    denominator = comb(total, n_b)
    p = 0.0
    for k in range(ok_b, min(n_b, ok) + 1):
        if ok - k <= n_a:
            p += comb(ok, k) * comb(total - ok, n_b - k) / denominator
    return min(1.0, p)


@dataclasses.dataclass(frozen=True)
class Verdict:
    #: continue | promote_b | keep_a | stop_guardrail | no_difference
    action: str
    reasons: tuple[str, ...] = ()
    delta: float = 0.0
    p_b_better: float = 1.0
    p_a_better: float = 1.0

    @property
    def decided(self) -> bool:
        return self.action != "continue"

    @property
    def winner(self) -> str:
        return {
            "promote_b": "b",
            "keep_a": "a",
            "stop_guardrail": "a",
            "no_difference": "a",
        }.get(self.action, "")


def _size_per_call(arm: Arm) -> float:
    return arm.chars / arm.n if arm.n else 0.0


def decide(a: Arm, b: Arm, guard: Guardrails = Guardrails()) -> Verdict:
    delta = b.success - a.success if a.n and b.n else 0.0
    p_b = fisher_greater(b.ok, b.n, a.ok, a.n)
    p_a = fisher_greater(a.ok, a.n, b.ok, b.n)
    # guardrails first: they protect users while evidence accumulates
    if b.n >= guard.guard_min_samples and a.n >= guard.guard_min_samples:
        reasons = []
        if delta < -guard.max_success_drop:
            reasons.append(
                f"B success {b.success:.2f} is {-delta:.2f} below A (limit {guard.max_success_drop})"
            )
        pa, pb = percentile(a.ms, 0.95), percentile(b.ms, 0.95)
        if pa and pb > pa * guard.max_latency_ratio:
            reasons.append(
                f"B p95 {pb} ms is over {guard.max_latency_ratio}x A's {pa} ms"
            )
        sa, sb = _size_per_call(a), _size_per_call(b)
        if sa and sb > sa * guard.max_size_ratio:
            reasons.append(f"B results are over {guard.max_size_ratio}x A's size")
        if reasons:
            return Verdict("stop_guardrail", tuple(reasons), delta, p_b, p_a)
    if a.n < guard.min_samples or b.n < guard.min_samples:
        return Verdict("continue", ("not enough calls yet",), delta, p_b, p_a)
    if p_b < guard.alpha:
        return Verdict("promote_b", (f"B better, p={p_b:.3f}",), delta, p_b, p_a)
    if p_a < guard.alpha:
        return Verdict("keep_a", (f"A better, p={p_a:.3f}",), delta, p_b, p_a)
    if min(a.n, b.n) >= guard.max_samples:
        sa, sb = _size_per_call(a), _size_per_call(b)
        lighter = sa > 0 and (sa - sb) / sa >= guard.min_size_saving
        if delta >= -guard.noninferior_margin and lighter:
            return Verdict(
                "promote_b",
                (f"no worse (delta {delta:+.2f}) and {(sa - sb) / sa:.0%} lighter",),
                delta,
                p_b,
                p_a,
            )
        return Verdict(
            "no_difference", ("no measurable difference at the cap",), delta, p_b, p_a
        )
    return Verdict("continue", ("no significant difference yet",), delta, p_b, p_a)


__all__ = ["Guardrails", "Verdict", "assign", "decide", "fisher_greater"]
