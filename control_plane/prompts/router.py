"""Pick the one prompt for a request."""

from __future__ import annotations

from typing import Sequence, Type

from control_plane.prompts.base import PromptBuilder
from control_plane.prompts.context import PromptContext


def pick(
    prompts: Sequence[Type[PromptBuilder]], ctx: PromptContext
) -> Type[PromptBuilder]:
    """The highest-priority prompt that matches ``ctx``, else the one default.

    Two matches with the same top priority, or no match and not exactly one default,
    raise ``LookupError`` rather than guess.
    """
    matching = [p for p in prompts if p.matches(ctx)]
    if matching:
        top = max(p.priority for p in matching)
        best = [p for p in matching if p.priority == top]
        if len(best) > 1:
            names = ", ".join(sorted(p.variant for p in best))
            raise LookupError(f"several prompts match equally: {names}")
        return best[0]
    defaults = [p for p in prompts if p.is_default]
    if len(defaults) != 1:
        raise LookupError(
            f"no prompt matches and there are {len(defaults)} defaults, not one"
        )
    return defaults[0]
