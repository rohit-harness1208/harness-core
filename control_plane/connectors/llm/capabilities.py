"""What each model accepts, so a use case can move between models by config.

A model switch used to mean a 400: ``reasoning.effort`` is rejected by the
GPT-4 family, ``none`` by ``gpt-6.1-sol`` and ``gpt-6-astra``, ``minimal`` by
every GPT-5.4+ model, ``temperature`` by GPT-5/5.6/6. The loop and the
use-case config must not know that, so the vendor plugs call
``adapt_params`` on the way out and the request carries only what the model
takes. Measured against the live endpoints on 2026-11-14 (Responses API; see
``adaptive-experiments/MODELS.md``).

Only models in the table are adapted. A model that is not listed keeps the
old behaviour: params pass through untouched (the use case's ``fallback``
still catches a rejection).

The effort a use case asks for is a *request for a level of thinking*, not a
literal: when the model does not offer it, the closest offered level is sent
(ties go up, because a too-small budget fails more than a too-big one).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: effort levels from least to most thinking
EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh")


@dataclass(frozen=True)
class ModelCapabilities:
    """What a model accepts on a request."""

    #: reasoning effort levels it takes; None = no ``reasoning`` parameter at all
    efforts: tuple[str, ...] | None
    #: whether a non-default ``temperature`` is accepted
    temperature: bool

    def effort(self, wanted: str) -> str | None:
        """The offered level closest to ``wanted`` (None: model does not reason)."""
        if self.efforts is None:
            return None
        if wanted in self.efforts or wanted not in EFFORT_ORDER:
            return wanted
        at = EFFORT_ORDER.index(wanted)
        return min(
            self.efforts,
            key=lambda level: (
                abs(EFFORT_ORDER.index(level) - at),
                -EFFORT_ORDER.index(level),
            ),
        )


_FULL = ("none", "low", "medium", "high", "xhigh")
_NO_NONE = ("low", "medium", "high", "xhigh")
_GPT5_ORIGINAL = ("minimal", "low", "medium", "high")

#: (model-name prefix, capabilities); the longest matching prefix wins
_TABLE: tuple[tuple[str, ModelCapabilities], ...] = (
    ("gpt-6.1-sol", ModelCapabilities(_NO_NONE, False)),
    ("gpt-6-astra", ModelCapabilities(_NO_NONE, False)),
    ("gpt-6", ModelCapabilities(_FULL, False)),  # gpt-6-sol, gpt-6-luna, gpt-6.1-terra
    ("gpt-5.6", ModelCapabilities(_FULL, False)),
    ("gpt-5.4-mini", ModelCapabilities(_FULL, True)),
    ("gpt-5.4-nano", ModelCapabilities(_FULL, True)),
    ("gpt-5-", ModelCapabilities(_GPT5_ORIGINAL, False)),  # gpt-5-mini, gpt-5-nano
    ("gpt-4o", ModelCapabilities(None, True)),
    ("gpt-4.1", ModelCapabilities(None, True)),
)


def capabilities_for(model: str) -> ModelCapabilities | None:
    """The capabilities of ``model`` (an Azure deployment name or an OpenAI
    model id), or None when it is not in the table."""
    best: tuple[int, ModelCapabilities] | None = None
    for prefix, caps in _TABLE:
        if model.startswith(prefix) and (best is None or len(prefix) > best[0]):
            best = (len(prefix), caps)
    return best[1] if best else None


def adapt_params(model: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """``params`` rewritten to what ``model`` accepts (a copy).

    Handles both spellings of the effort: the Responses API ``reasoning``
    dict (``{"effort": ..., "summary": ...}``) and Chat Completions
    ``reasoning_effort``. A model with no reasoning loses both; an offered-
    level mismatch is moved to the closest offered level; ``temperature`` is
    dropped where it is rejected.
    """
    out = dict(params)
    caps = capabilities_for(model)
    if caps is None:
        return out
    reasoning = out.get("reasoning")
    if isinstance(reasoning, Mapping):
        if caps.efforts is None:
            out.pop("reasoning")
        elif "effort" in reasoning:
            out["reasoning"] = {**reasoning, "effort": caps.effort(reasoning["effort"])}
    if "reasoning_effort" in out:
        if caps.efforts is None:
            out.pop("reasoning_effort")
        else:
            out["reasoning_effort"] = caps.effort(out["reasoning_effort"])
    if not caps.temperature:
        out.pop("temperature", None)
    return out
