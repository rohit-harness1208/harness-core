"""What the runtime plug needs to leave the learner a usable trace."""

from __future__ import annotations

from typing import Any, Iterable

from control_plane.agent.adaptive.learning.domain.digest import text_of


def request_text(messages: Iterable[Any]) -> str:
    """The text of the last human message of the turn's input (duck-typed
    LangChain messages: ``type == "human"`` and ``content``)."""
    last = ""
    for message in messages:
        if getattr(message, "type", "") == "human":
            last = text_of(getattr(message, "content", ""))
    return last


__all__ = ["request_text"]
