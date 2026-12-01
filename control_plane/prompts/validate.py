"""Check every client's prompt files before serving a request.

A broken markdown file should stop the service at startup with a message naming the file,
not fail one rep's request later. The entrypoints call ``check`` with each client's
provider; tests call ``problems`` on the real tree.
"""

from __future__ import annotations

from typing import Iterable, Tuple

from control_plane.prompts.provider import BasePromptProvider
from control_plane.prompts.registry import registry


def problems(providers: Iterable[BasePromptProvider]) -> Tuple[str, ...]:
    """Every problem found in the providers' files and prompts, as messages."""
    found = []
    for provider in providers:
        found.extend(provider.problems())
        for kind in registry.kinds(provider.client):
            prompts = registry.all(provider.client, kind)
            for prompt in prompts:
                found.extend(prompt.problems())
            for channel in {getattr(p, "channel", None) for p in prompts}:
                defaults = [
                    p.variant
                    for p in prompts
                    if getattr(p, "channel", None) == channel and p.is_default
                ]
                if len(defaults) != 1:
                    found.append(
                        f"{provider.client} {kind} {channel}: {len(defaults)} default "
                        "prompts, not one"
                    )
    return tuple(found)


def check(providers: Iterable[BasePromptProvider]) -> None:
    """Raise if anything is wrong, listing every problem."""
    found = problems(providers)
    if found:
        raise RuntimeError("Prompt files are broken:\n" + "\n".join(found))
