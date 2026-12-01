"""Which LangGraph checkpointer a turn's graph keeps its state in.

The chat agent's graph state lives for one turn: the session's history is
loaded from the conversation store at the start of each turn and the turn's
messages are saved there at the end, so an in-memory saver per turn is enough
(as the old agent compiled its graph with a new ``InMemorySaver``). The
kernel resolves the choice by name (``memory``, the default).
"""

from __future__ import annotations

from typing import Any, Callable

from langgraph.checkpoint.memory import InMemorySaver

CheckpointerFactory = Callable[[], Any]


def memory_checkpointer() -> Any:
    """A new in-memory saver (one per turn)."""
    return InMemorySaver()


__all__ = ["CheckpointerFactory", "memory_checkpointer"]
