"""A turn that starts before the question is final, and what it may not do until it is.

A voice call can begin the agent's turn on what the caller has said so far, so the answer is
ready when the call hands the question over. Until the question is confirmed such a turn is
speculative: it may read, compute and draw, and it must not change anything. A tool that could
(a write, or one that declares nothing) waits at its call until the turn is adopted; if the
question turns out different the turn is dropped and that call is cancelled before it runs.

This module is only the hold: a context variable the runtime reads at each tool call. Who starts
speculative turns, and when one is adopted, is a plugin's business (``features.voice.plugins``).
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from typing import Optional


class Speculation:
    """One speculative turn's gate: closed until ``adopt``, cancelled by ``drop``."""

    def __init__(self) -> None:
        self._open = asyncio.Event()
        self._dropped = False

    @property
    def adopted(self) -> bool:
        return self._open.is_set() and not self._dropped

    def adopt(self) -> None:
        self._open.set()

    def drop(self) -> None:
        self._dropped = True
        self._open.set()

    async def hold(self) -> None:
        """Wait until adopted. A dropped turn raises ``CancelledError`` here, before the call."""
        await self._open.wait()
        if self._dropped:
            raise asyncio.CancelledError()


_CURRENT: ContextVar[Optional[Speculation]] = ContextVar("speculation", default=None)


def speculating() -> Optional[Speculation]:
    """The gate of the turn running in this context (None: a normal turn)."""
    return _CURRENT.get()


def begin(speculation: Speculation):
    """Mark the current context's turn speculative; returns the token for ``end``."""
    return _CURRENT.set(speculation)


def end(token) -> None:
    _CURRENT.reset(token)


__all__ = ["Speculation", "begin", "end", "speculating"]
