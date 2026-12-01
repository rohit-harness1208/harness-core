"""Registry metrics, SLAs, stale and dead detection, author feedback (pure).

All numbers come from the folded log (``RegistryFold``); thresholds are data
(``Sla``, ``Staleness``). Nothing here asks a model anything.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.registry.domain.fold import (
    Key,
    RegistryFold,
    Usage,
    percentile,
)

DAY_MS = 86_400_000


@dataclasses.dataclass(frozen=True)
class Sla:
    """What a tier promises. An entry with fewer than ``min_calls`` calls is
    not judged (too little evidence)."""

    min_success: float = 0.9
    max_p95_ms: int = 5_000
    min_calls: int = 5


@dataclasses.dataclass(frozen=True)
class Staleness:
    #: no use for this long is stale (an entry never used counts from creation)
    stale_days: int = 30
    #: this many calls and none succeeded is dead
    dead_min_calls: int = 5


DEFAULT_SLAS: Mapping[str, Sla] = {
    "platform": Sla(0.98, 2_000, 5),
    "core": Sla(0.95, 3_000, 5),
    "standard": Sla(0.9, 5_000, 5),
    "experimental": Sla(0.7, 10_000, 5),
}


@dataclasses.dataclass(frozen=True)
class Entry:
    """One registry entry as the metrics see it."""

    kind: str
    name: str
    hash: str
    created_ms: int
    state: str = "active"  # active | pending | archived


def owner_of(fold: RegistryFold, entry: Entry, default: str = "") -> str:
    meta = fold.meta.get((entry.kind, entry.name))
    return meta.owner if meta and meta.owner else default


def tier_of(fold: RegistryFold, entry: Entry) -> str:
    meta = fold.meta.get((entry.kind, entry.name))
    return meta.tier if meta else "experimental"


def breaches(usage: Optional[Usage], sla: Sla) -> list[str]:
    if usage is None or usage.calls < sla.min_calls:
        return []
    out = []
    if usage.success < sla.min_success:
        out.append(f"success {usage.success:.2f} < {sla.min_success:.2f}")
    p95 = percentile(usage.ms, 0.95)
    if usage.ms and p95 > sla.max_p95_ms:
        out.append(f"p95 {p95} ms > {sla.max_p95_ms} ms")
    return out


def stale_or_dead(
    usage: Optional[Usage], entry: Entry, now_ms: int, rule: Staleness
) -> str:
    """``""``, ``"stale"`` or ``"dead"``."""
    if usage is not None and usage.calls >= rule.dead_min_calls and usage.ok == 0:
        return "dead"
    last = usage.last_ms if usage and usage.last_ms else entry.created_ms
    if last and now_ms - last > rule.stale_days * DAY_MS:
        return "stale"
    return ""


def usage_row(
    fold: RegistryFold, entry: Entry, now_ms: int, sla: Sla, rule: Staleness
) -> dict[str, Any]:
    use = fold.usage.get((entry.kind, entry.name))
    return {
        "kind": entry.kind,
        "name": entry.name,
        "owner": owner_of(fold, entry),
        "tier": tier_of(fold, entry),
        "calls": use.calls if use else 0,
        "success": round(use.success, 3) if use and use.calls else None,
        "p50_ms": percentile(use.ms, 0.5) if use else 0,
        "p95_ms": percentile(use.ms, 0.95) if use else 0,
        "result_tokens": (use.chars // 4) if use else 0,
        "last_used_ms": use.last_ms if use else 0,
        "errors": dict(use.errors) if use else {},
        "health": stale_or_dead(use, entry, now_ms, rule) or "ok",
        "sla_breaches": breaches(use, sla),
    }


def registry_metrics(
    fold: RegistryFold,
    entries: Sequence[Entry],
    now_ms: int,
    *,
    slas: Mapping[str, Sla] = DEFAULT_SLAS,
    rule: Staleness = Staleness(),
    pending: int = 0,
) -> dict[str, Any]:
    """Counts, coverage and SLA status over ``entries``."""
    by_tier: dict[str, int] = {}
    by_state: dict[str, int] = {}
    owned = pinned = 0
    stale: list[str] = []
    dead: list[str] = []
    breached: list[dict[str, Any]] = []
    all_ms: list[int] = []
    calls = ok = 0
    for entry in entries:
        tier = tier_of(fold, entry)
        by_tier[tier] = by_tier.get(tier, 0) + 1
        by_state[entry.state] = by_state.get(entry.state, 0) + 1
        owned += 1 if owner_of(fold, entry) else 0
        pinned += 1 if fold.pinned.get((entry.kind, entry.name)) else 0
        use = fold.usage.get((entry.kind, entry.name))
        if use is not None:
            calls += use.calls
            ok += use.ok
            all_ms.extend(use.ms[-50:])
        health = stale_or_dead(use, entry, now_ms, rule)
        if health == "dead":
            dead.append(entry.name)
        elif health == "stale":
            stale.append(entry.name)
        problems = breaches(use, slas.get(tier, DEFAULT_SLAS["experimental"]))
        if problems:
            breached.append({"name": entry.name, "tier": tier, "breaches": problems})
    total = len(entries)
    return {
        "entries": total,
        "by_tier": by_tier,
        "by_state": by_state,
        "with_owner": owned,
        "owner_coverage": round(owned / total, 3) if total else None,
        "enabled_pins": pinned,
        "pending_decisions": pending,
        "calls": calls,
        "success": round(ok / calls, 3) if calls else None,
        "p50_ms": percentile(all_ms, 0.5),
        "p95_ms": percentile(all_ms, 0.95),
        "stale": len(stale),
        "dead": len(dead),
        "stale_names": stale[:20],
        "dead_names": dead[:20],
        "sla_breaches": breached[:20],
        "sla_breach_count": len(breached),
    }


def author_feedback(
    fold: RegistryFold,
    entries: Sequence[Entry],
    now_ms: int,
    *,
    slas: Mapping[str, Sla] = DEFAULT_SLAS,
    rule: Staleness = Staleness(),
) -> dict[str, list[dict[str, Any]]]:
    """Per owner, what to fix: failing evals, SLA breaches, top error kinds,
    stale or dead entries. Entries with nothing to report are left out."""
    out: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        key: Key = (entry.kind, entry.name)
        use = fold.usage.get(key)
        issues: list[str] = []
        ev = fold.evals.get(key)
        if ev is not None and ev.passed < ev.total:
            issues.append(
                f"declared checks failing: {ev.total - ev.passed} of {ev.total}"
            )
        issues += breaches(
            use, slas.get(tier_of(fold, entry), DEFAULT_SLAS["experimental"])
        )
        health = stale_or_dead(use, entry, now_ms, rule)
        if health:
            issues.append(health)
        if not issues:
            continue
        top = sorted((use.errors if use else {}).items(), key=lambda kv: -kv[1])[:3]
        out.setdefault(owner_of(fold, entry, "unowned"), []).append(
            {
                "name": entry.name,
                "kind": entry.kind,
                "issues": issues,
                "top_errors": [{"kind": k, "count": n} for k, n in top],
                "failures": list(ev.failures[:3]) if ev else [],
            }
        )
    return out


__all__ = [
    "DEFAULT_SLAS",
    "Entry",
    "Sla",
    "Staleness",
    "author_feedback",
    "breaches",
    "registry_metrics",
    "stale_or_dead",
    "usage_row",
]
