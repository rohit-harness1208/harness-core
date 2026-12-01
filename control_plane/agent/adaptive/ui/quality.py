"""The quality gate for generated UI: render it, look at it, return reasons.

Ported from harness-next's card gate (packages/cards/src/gate.ts): static checks
are not enough, because a card can pass every rule and still be blank, overflow
a phone, carry unreadable text or throw on first render. So the artifact is
rendered headlessly (a ``RenderProbe``, here a port; ``ui/probe.py`` is the
Chromium adapter) at phone widths, the ``RenderReport`` is judged by pure code
(errors, blank, overflow, external requests, contrast, literal colors), and an
optional ``Screener`` (a vision model) judges legibility on the first paint.

Every failure is a ``Violation`` with a rule and a fix so the agent repairs and
retries. With no probe configured the gate degrades to a warning unless
``require_probe`` is set (a release posture), exactly as in harness-next.
"""

from __future__ import annotations

import dataclasses
from typing import Awaitable, Callable, Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.report import Violation

PHONE_WIDTHS = (360, 480)
MIN_TEXT_CHARS = 12
MAX_WORDS = 160
LAYOUT_SHIFT_BUDGET = 0.02


@dataclasses.dataclass(frozen=True)
class ProbeInput:
    kind: str
    source: str
    width: int
    #: design token name (no ``--``) -> value, set as CSS variables on the page
    tokens: Mapping[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class RenderReport:
    rendered: bool
    text_chars: int = 0
    words: int = 0
    overflow_x: bool = False
    content_height: int = 0
    #: uncaught errors, console errors, failed mounts
    errors: tuple[str, ...] = ()
    #: every non-data request the page tried to make (all are blocked)
    external_requests: tuple[str, ...] = ()
    #: elements whose inline style carries a literal color
    literal_colors: int = 0
    #: "text snippet: ratio" for text below its WCAG threshold
    low_contrast: tuple[str, ...] = ()
    layout_shift: float = 0.0
    screenshot: Optional[bytes] = None


@dataclasses.dataclass(frozen=True)
class ScreenerVerdict:
    passed: bool
    reasons: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ScreenerInput:
    kind: str
    source: str
    report: RenderReport
    screenshot: bytes


RenderProbe = Callable[[ProbeInput], Awaitable[RenderReport]]
Screener = Callable[[ScreenerInput], Awaitable[ScreenerVerdict]]


@dataclasses.dataclass(frozen=True)
class QualityResult:
    violations: tuple[Violation, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.violations


def judge_report(
    report: RenderReport, width: int, *, max_words: int = MAX_WORDS
) -> list[Violation]:
    """Pure judgement of one render report."""
    if not report.rendered:
        return [
            Violation(
                "render_failed",
                "the card did not render"
                + (f": {report.errors[0][:200]}" if report.errors else ""),
                "fix the error shown; a default-exported component must return JSX",
            )
        ]
    found: list[Violation] = []
    if report.errors:
        found.append(
            Violation(
                "render_errors",
                "runtime errors on first render: "
                + " | ".join(e[:160] for e in report.errors[:3]),
                "fix the code that throws (undefined props? missing default values?)",
            )
        )
    if report.external_requests:
        found.append(
            Violation(
                "render_external",
                "the card tried to load external resources: "
                + ", ".join(r[:80] for r in report.external_requests[:3]),
                "a card is self-contained; remove the url",
            )
        )
    if report.text_chars < MIN_TEXT_CHARS:
        found.append(
            Violation(
                "render_blank",
                f"first paint is blank or nearly ({report.text_chars} visible characters)",
                "show the information: labels and values, not an empty frame",
            )
        )
    if report.overflow_x:
        found.append(
            Violation(
                "render_overflow",
                f"content overflows horizontally at {width}px width",
                "let content wrap or shrink; avoid fixed widths and nowrap",
            )
        )
    if report.words > max_words:
        found.append(
            Violation(
                "render_dense",
                f"the card holds {report.words} words; the limit is {max_words}",
                "a card is a glance: cut it down",
            )
        )
    if report.literal_colors:
        found.append(
            Violation(
                "render_literal",
                f"{report.literal_colors} element(s) use literal colors",
                "use var(--token) from the design system",
            )
        )
    if report.low_contrast:
        found.append(
            Violation(
                "render_contrast",
                "text with too little contrast: " + "; ".join(report.low_contrast[:3]),
                "pair text and background tokens that are meant to be read together",
            )
        )
    if report.layout_shift > LAYOUT_SHIFT_BUDGET:
        found.append(
            Violation(
                "render_shift",
                f"layout shifts while loading ({report.layout_shift:.3f} > {LAYOUT_SHIFT_BUDGET})",
                "reserve space; do not change sizes after first paint",
            )
        )
    return found


class QualityGate:
    def __init__(
        self,
        probe: Optional[RenderProbe] = None,
        screener: Optional[Screener] = None,
        *,
        widths: Sequence[int] = PHONE_WIDTHS,
        require_probe: bool = False,
        max_words: int = MAX_WORDS,
    ) -> None:
        self.probe = probe
        self.screener = screener
        self.widths = tuple(widths)
        self.require_probe = require_probe
        self.max_words = max_words

    async def check(
        self, kind: str, source: str, tokens: Optional[Mapping[str, str]] = None
    ) -> QualityResult:
        warnings: list[str] = []
        if self.probe is None:
            if self.require_probe:
                return QualityResult(
                    (
                        Violation(
                            "render_unavailable",
                            "no render probe is configured, so the card cannot be verified",
                        ),
                    )
                )
            return QualityResult(
                (), ("render probe not configured: static checks only",)
            )
        last: Optional[RenderReport] = None
        for width in self.widths:
            try:
                report = await self.probe(ProbeInput(kind, source, width, tokens or {}))
            except Exception as error:  # fail closed: say what broke
                return QualityResult(
                    (
                        Violation(
                            "render_unavailable",
                            f"the render probe failed ({type(error).__name__}: {str(error)[:120]})",
                        ),
                    )
                )
            failures = judge_report(report, width, max_words=self.max_words)
            if failures:
                return QualityResult(tuple(failures), tuple(warnings))
            last = report
        if self.screener is not None and last is not None and last.screenshot:
            try:
                verdict = await self.screener(
                    ScreenerInput(kind, source, last, last.screenshot)
                )
            except Exception as error:  # an outage must not block, but is visible
                warnings.append(
                    f"visual screener unavailable ({type(error).__name__}); not judged"
                )
                return QualityResult((), tuple(warnings))
            if not verdict.passed:
                reasons = "; ".join(verdict.reasons)[:400] or "no reason given"
                return QualityResult(
                    (
                        Violation(
                            "screener",
                            f"visual screener rejected the card: {reasons}",
                            "fix what it names (legibility, hierarchy, crowding) and retry",
                        ),
                    ),
                    tuple(warnings),
                )
        return QualityResult((), tuple(warnings))


__all__ = [
    "LAYOUT_SHIFT_BUDGET",
    "MAX_WORDS",
    "PHONE_WIDTHS",
    "ProbeInput",
    "QualityGate",
    "QualityResult",
    "RenderProbe",
    "RenderReport",
    "Screener",
    "ScreenerInput",
    "ScreenerVerdict",
    "judge_report",
]
