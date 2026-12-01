"""Composite pin/stop score blending — tenant-agnostic, pure functions.

The provider supplies the *non-proximity* normalized factors
(:meth:`SmartRoutingProvider.score_factors`). The Smart Routing service derives
the **proximity** factor here (straight-line on a plain territory load — no
Google call, so the load stays fast and free) and blends everything with the
tenant's configured ``score_weights``.

The blend is normalized by the total configured weight so the final score is
always in ``[0, 1]`` regardless of how the weights are tuned (they sum to ``1.0``
in the first client's config today, but a re-tuned config must never push a score out of
range).

Copied from ``smart_routing/services/scoring.py``. Unchanged.
"""

from __future__ import annotations

from typing import Mapping, Optional

PROXIMITY_KEY = "proximity"


def clamp01(value: float) -> float:
    """Clamp a value to the ``[0, 1]`` interval."""
    return max(0.0, min(1.0, value))


def proximity_factor(
    straight_line_mi: Optional[float], radius_miles: Optional[float]
) -> float:
    """Normalized ``0..1`` closeness term (1.0 at the origin, 0.0 at the edge).

    Uses straight-line distance only — the plain territory load never calls
    Google. Returns ``0.0`` when distance or a positive radius is unavailable.
    """
    if straight_line_mi is None or radius_miles is None or radius_miles <= 0:
        return 0.0
    return clamp01(1.0 - float(straight_line_mi) / float(radius_miles))


def compute_score(
    factors: Mapping[str, float],
    proximity: float,
    weights: Mapping[str, float],
) -> float:
    """Weight-normalized blend of the provider factors + the proximity term.

    ``factors`` are the provider's non-proximity inputs; ``proximity`` is folded
    in under the ``proximity`` weight (if the tenant configured one). The result
    is rounded to 2 decimals and clamped to ``[0, 1]``.
    """
    blended: dict[str, float] = dict(factors)
    if PROXIMITY_KEY in weights:
        blended[PROXIMITY_KEY] = proximity

    total_weight = sum(abs(float(w)) for w in weights.values())
    if total_weight <= 0:
        return 0.0

    raw = sum(float(weights.get(key, 0.0)) * value for key, value in blended.items())
    return round(clamp01(raw / total_weight), 2)
