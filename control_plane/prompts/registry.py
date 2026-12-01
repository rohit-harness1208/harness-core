"""The one list of every prompt, filled by the prompts themselves as they are defined."""

from __future__ import annotations

from typing import Dict, Tuple, Type


class PromptRegistry:
    """Prompt classes by client and kind. Two prompts with one variant name are rejected."""

    def __init__(self) -> None:
        self._prompts: Dict[Tuple[str, str], Dict[str, type]] = {}

    def register(self, prompt: Type) -> None:
        variants = self._prompts.setdefault((prompt.client, prompt.kind), {})
        existing = variants.get(prompt.variant)
        if existing is not None and _name(existing) != _name(prompt):
            raise ValueError(
                f"prompt variant {prompt.variant!r} is defined twice: "
                f"{_name(existing)} and {_name(prompt)}"
            )
        variants[prompt.variant] = prompt

    def all(self, client: str, kind: str) -> Tuple[type, ...]:
        return tuple(self._prompts.get((client, kind), {}).values())

    def kinds(self, client: str) -> Tuple[str, ...]:
        return tuple(sorted(kind for c, kind in self._prompts if c == client))

    def forget(self, client: str) -> None:
        """Drop every prompt of ``client``. For tests that define throwaway prompts."""
        for key in [key for key in self._prompts if key[0] == client]:
            del self._prompts[key]


def _name(prompt: type) -> str:
    return f"{prompt.__module__}.{prompt.__qualname__}"


registry = PromptRegistry()
