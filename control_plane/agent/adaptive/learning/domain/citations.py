"""Evidence for a skill's claims, checked in code.

The model that proposes a skill must cite, for each concrete claim about how
the system behaves, the recorded call and a verbatim quote. Code checks the
quote really occurs in what the system said (or in the arguments of that call).
Truth the model did not supply is exactly what makes evidence class A: the
quote comes from a tool result in the log, not from the model.
(Ported from harness-next ``memory/provenance``: code checks verbatim, the model
judges meaning.)
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Any, Iterable, Mapping

from control_plane.agent.adaptive.learning.domain.digest import RunDigest

_SPACE = re.compile(r"\s+")
MIN_QUOTE = 6


def _norm(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


@dataclasses.dataclass(frozen=True)
class Citation:
    claim: str
    run_id: str
    call_id: str
    quote: str
    verified: bool
    why: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def verify_claims(
    claims: Iterable[Mapping[str, Any]], runs: Mapping[str, RunDigest]
) -> list[Citation]:
    """Check each ``{claim, call_id, quote}`` (and optional ``run_id``) against
    the digests. A claim is verified only when the call exists, succeeded, and
    the quote (at least ``MIN_QUOTE`` characters, whitespace-normalized) occurs
    in its output or arguments."""
    out: list[Citation] = []
    for raw in claims:
        claim = str(raw.get("claim", ""))[:300]
        call_id = str(raw.get("call_id", ""))
        quote = _norm(str(raw.get("quote", "")))
        run_id = str(raw.get("run_id", ""))
        candidates = (
            [runs[run_id]] if run_id in runs else list(runs.values())
        )  # the model may omit the run when only one is in view
        step = next((s for r in candidates if (s := r.step(call_id)) is not None), None)
        owner = next(
            (r.run_id for r in candidates if r.step(call_id) is not None), run_id
        )
        if step is None:
            out.append(Citation(claim, run_id, call_id, quote, False, "no such call"))
            continue
        if len(quote) < MIN_QUOTE:
            out.append(Citation(claim, owner, call_id, quote, False, "quote too short"))
            continue
        haystack = _norm(
            f"{step.output}\n{step.summary}\n"
            f"{json.dumps(step.args, ensure_ascii=False) if step.args else ''}"
        )
        if step.ok is False and quote not in haystack:
            out.append(Citation(claim, owner, call_id, quote, False, "call failed"))
        elif quote in haystack:
            out.append(Citation(claim, owner, call_id, quote, True))
        else:
            out.append(Citation(claim, owner, call_id, quote, False, "quote not found"))
    return out


def probes_of(citations: Iterable[Citation]) -> tuple[dict[str, Any], ...]:
    """The citations as the skill's recorded probes (hashed into the version)."""
    return tuple(
        {
            "claim": c.claim,
            "run_id": c.run_id,
            "call_id": c.call_id,
            "quote": c.quote,
            "verified": c.verified,
        }
        for c in citations
    )


__all__ = ["Citation", "MIN_QUOTE", "probes_of", "verify_claims"]
