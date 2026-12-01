"""Watchdog math: observations, baselines from observed behavior, detection.

Pure and deterministic. Detection never involves a model: it compares what a
tool does now with what it normally did (failure rate, latency, the shape of
its output, empty results, version churn). A model only decides which signals
matter for a tool (the ``SignalPlan``) and what a detected change MEANS; its
answer can raise a severity but never lower the floor the evidence implies
(ported from harness-next ``learner/baseline.ts`` and ``watchdog.ts``).
"""

from __future__ import annotations

import dataclasses
import json
import statistics
from typing import Any, Iterable, Mapping, Optional, Sequence

from control_plane.agent.adaptive.learning.domain.stats import fisher_one_sided

SIGNAL_KINDS = (
    "failure_rate",
    "latency",
    "shape_drift",
    "empty_results",
    "version_churn",
)
SEVERITIES = ("cosmetic", "breaking", "scope")


def severity_rank(severity: str) -> int:
    return SEVERITIES.index(severity) if severity in SEVERITIES else 0


def max_severity(*severities: str) -> str:
    return max(severities, key=severity_rank)


@dataclasses.dataclass(frozen=True)
class Observation:
    """One run of a tool, live (from the log) or a scheduled probe."""

    tool: str
    version: str  # content hash of the version that ran
    ts_ms: int
    ok: bool
    duration_ms: int = 0
    error_kind: str = ""
    shape: Optional[Mapping[str, str]] = None  # None: not JSON (plain text)
    empty: bool = False
    source: str = "probe"  # probe | live
    #: the arguments and error text (capped), so a fix can be shown the failure
    args: Optional[Mapping[str, Any]] = None
    message: str = ""


# ---------- output shape ----------


def _walk(value: Any, path: str, out: dict[str, str], depth: int) -> None:
    if isinstance(value, dict):
        out[path or "$"] = "object"
        if depth >= 4:
            return
        for key, item in value.items():
            _walk(item, f"{path}.{key}" if path else f"$.{key}", out, depth + 1)
    elif isinstance(value, list):
        out[path or "$"] = "array"
        if value and depth < 4:
            _walk(value[0], f"{path}[]" if path else "$[]", out, depth + 1)
    elif isinstance(value, bool):
        out[path or "$"] = "bool"
    elif isinstance(value, int):
        out[path or "$"] = "number"
    elif isinstance(value, float):
        out[path or "$"] = "number"
    elif value is None:
        out[path or "$"] = "null"
    else:
        out[path or "$"] = "string"


def shape_of(text: str) -> Optional[dict[str, str]]:
    """The structure of a JSON output as ``{path: type}`` (arrays look at their
    first element); None for text that is not a JSON object or array."""
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        value = json.loads(stripped)
    except ValueError:
        return None
    out: dict[str, str] = {}
    _walk(value, "", out, 0)
    return out


def is_empty(text: str) -> bool:
    """Nothing came back: blank, null, an empty object or array, or a JSON
    object whose every value is empty. Structure only."""
    stripped = text.strip()
    if stripped in ("", "null", "{}", "[]", '""', "none", "None"):
        return True
    try:
        value = json.loads(stripped)
    except ValueError:
        return False

    def empty(v: Any) -> bool:
        if v is None or v == "" or v == [] or v == {}:
            return True
        if isinstance(v, dict):
            return all(empty(x) for x in v.values())
        if isinstance(v, list):
            return all(empty(x) for x in v)
        return False

    return empty(value)


# ---------- baseline ----------


@dataclasses.dataclass(frozen=True)
class SignalPlan:
    """Which signals matter for one tool and how (designed by a model from the
    tool's description, schema and sample outputs; defaults need none)."""

    signals: tuple[str, ...] = SIGNAL_KINDS
    critical_fields: tuple[str, ...] = ()
    empty_is_normal: bool = False
    latency_factor: float = 4.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SignalPlan:
        return cls(
            signals=tuple(
                s for s in data.get("signals", SIGNAL_KINDS) if s in SIGNAL_KINDS
            ),
            critical_fields=tuple(data.get("critical_fields", ())),
            empty_is_normal=bool(data.get("empty_is_normal", False)),
            latency_factor=float(data.get("latency_factor", 4.0)),
            note=str(data.get("note", "")),
        )


@dataclasses.dataclass(frozen=True)
class Baseline:
    """What a tool normally does, from observed behavior of one version."""

    tool: str
    version: str
    n: int
    failure_rate: float
    latency_median: float
    required: tuple[str, ...]  # output paths present in nearly every success
    types: Mapping[str, str]
    empty_rate: float
    json_output: bool

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["required"] = list(self.required)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Baseline:
        return cls(
            tool=data["tool"],
            version=data["version"],
            n=int(data["n"]),
            failure_rate=float(data["failure_rate"]),
            latency_median=float(data["latency_median"]),
            required=tuple(data.get("required", ())),
            types=dict(data.get("types", {})),
            empty_rate=float(data["empty_rate"]),
            json_output=bool(data.get("json_output", False)),
        )


def build_baseline(
    observations: Sequence[Observation], *, required_share: float = 0.9
) -> Baseline:
    """Learn the baseline from ``observations`` of ONE version."""
    if not observations:
        raise ValueError("a baseline needs observations")
    ok = [o for o in observations if o.ok]
    shaped = [o for o in ok if o.shape is not None]
    required: list[str] = []
    types: dict[str, str] = {}
    if shaped:
        counts: dict[str, int] = {}
        for o in shaped:
            for path, kind in (o.shape or {}).items():
                counts[path] = counts.get(path, 0) + 1
                types.setdefault(path, kind)
        required = sorted(
            p for p, c in counts.items() if c / len(shaped) >= required_share
        )
    return Baseline(
        tool=observations[0].tool,
        version=observations[0].version,
        n=len(observations),
        failure_rate=1 - len(ok) / len(observations),
        latency_median=statistics.median(o.duration_ms for o in ok) if ok else 0.0,
        required=tuple(required),
        types=types,
        empty_rate=(sum(o.empty for o in ok) / len(ok)) if ok else 0.0,
        json_output=bool(shaped) and len(shaped) / max(1, len(ok)) >= 0.5,
    )


# ---------- detection ----------


@dataclasses.dataclass(frozen=True)
class Signal:
    kind: str
    #: the lowest severity this evidence can mean; the model may raise it only
    floor: str
    detail: str
    data: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "floor": self.floor,
            "detail": self.detail,
            "data": dict(self.data),
        }


@dataclasses.dataclass(frozen=True)
class DetectConfig:
    min_window: int = 3
    failure_margin: float = 0.4
    min_failures: int = 2
    failure_p: float = 0.2
    latency_floor_ms: float = 200.0
    empty_margin: float = 0.5
    churn_limit: int = 4


def detect(
    baseline: Baseline,
    plan: SignalPlan,
    window: Sequence[Observation],
    *,
    versions_seen: Iterable[str] = (),
    config: DetectConfig = DetectConfig(),
) -> list[Signal]:
    """Signals in ``window`` (recent observations of the baselined version)
    against ``baseline``. Pure; the engine decides how many cycles a signal
    must persist before acting."""
    out: list[Signal] = []
    wanted = set(plan.signals)
    ok = [o for o in window if o.ok]
    failed = [o for o in window if not o.ok]

    if "failure_rate" in wanted and len(window) >= config.min_window:
        rate = len(failed) / len(window)
        base_failed = round(baseline.failure_rate * baseline.n)
        p = fisher_one_sided(len(failed), len(window), base_failed, baseline.n)
        if (
            rate - baseline.failure_rate >= config.failure_margin
            and len(failed) >= config.min_failures
            and p < config.failure_p
        ):
            kinds = sorted({o.error_kind or "error" for o in failed})
            out.append(
                Signal(
                    "failure_rate",
                    "breaking",
                    f"{len(failed)} of {len(window)} recent runs failed "
                    f"(baseline {baseline.failure_rate:.0%}); errors: {', '.join(kinds)}",
                    {"failed": len(failed), "runs": len(window), "errors": kinds},
                )
            )

    if "latency" in wanted and ok:
        median = statistics.median(o.duration_ms for o in ok)
        limit = max(
            baseline.latency_median * plan.latency_factor, config.latency_floor_ms
        )
        if len(ok) >= config.min_window and median > limit:
            out.append(
                Signal(
                    "latency",
                    "cosmetic",
                    f"median {median:.0f} ms against a baseline of "
                    f"{baseline.latency_median:.0f} ms",
                    {"median_ms": median, "baseline_ms": baseline.latency_median},
                )
            )

    shaped = [o for o in ok if o.shape is not None]
    if "shape_drift" in wanted and baseline.json_output and ok:
        absent_text = [o for o in ok if o.shape is None]
        if len(absent_text) / len(ok) > 0.5 and len(ok) >= config.min_window:
            out.append(
                Signal(
                    "shape_drift",
                    "breaking",
                    "the output stopped being a JSON object or array",
                    {"text_outputs": len(absent_text)},
                )
            )
        elif len(shaped) >= max(2, config.min_window - 1):
            watched = set(baseline.required) | set(plan.critical_fields)
            missing, retyped = [], []
            for path in sorted(watched):
                have = [o for o in shaped if path in (o.shape or {})]
                if len(have) / len(shaped) < 0.5:
                    missing.append(path)
                elif path in baseline.types:
                    types = {(o.shape or {})[path] for o in have}
                    if (
                        types != {baseline.types[path]}
                        and baseline.types[path] != "null"
                    ):
                        retyped.append(path)
            added = sorted(
                {p for o in shaped for p in (o.shape or {}) if p not in baseline.types}
            )
            if missing or retyped:
                out.append(
                    Signal(
                        "shape_drift",
                        "breaking",
                        "output changed: "
                        + (f"missing {missing}" if missing else "")
                        + (" " if missing and retyped else "")
                        + (f"retyped {retyped}" if retyped else "")
                        + (f"; new {added}" if added else ""),
                        {"missing": missing, "retyped": retyped, "added": added},
                    )
                )
            elif added and not (watched - set(baseline.types)):
                out.append(
                    Signal(
                        "shape_drift",
                        "cosmetic",
                        f"new output fields {added}",
                        {"added": added},
                    )
                )

    # When empty is a normal answer for the tool, live traffic may legitimately
    # be empty; the scheduled probes use known-good inputs, so a probe that
    # starts coming back empty is a change whatever the plan says.
    sample = [o for o in ok if o.source == "probe"] if plan.empty_is_normal else ok
    if "empty_results" in wanted and sample:
        rate = sum(o.empty for o in sample) / len(sample)
        if (
            len(sample) >= config.min_window
            and rate - baseline.empty_rate >= config.empty_margin
        ):
            out.append(
                Signal(
                    "empty_results",
                    "breaking",
                    f"{rate:.0%} of recent results are empty (baseline "
                    f"{baseline.empty_rate:.0%})",
                    {"rate": rate, "baseline": baseline.empty_rate},
                )
            )

    if "version_churn" in wanted:
        distinct = set(versions_seen)
        if len(distinct) >= config.churn_limit:
            out.append(
                Signal(
                    "version_churn",
                    "cosmetic",
                    f"{len(distinct)} versions of this tool in the recent window",
                    {"versions": len(distinct)},
                )
            )
    return out


def signature(signals: Sequence[Signal]) -> str:
    """A stable key of what is wrong (kind + the detail class), so the same
    unresolved situation is not announced or classified twice."""
    return "|".join(sorted(f"{s.kind}:{s.floor}" for s in signals))


__all__ = [
    "Baseline",
    "DetectConfig",
    "Observation",
    "SEVERITIES",
    "SIGNAL_KINDS",
    "Signal",
    "SignalPlan",
    "build_baseline",
    "detect",
    "is_empty",
    "max_severity",
    "severity_rank",
    "shape_of",
    "signature",
]
