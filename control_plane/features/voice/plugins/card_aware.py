"""The ``card_aware`` voice plugin: the speaker knows what is on the caller's screen.

A card built beside the answer lands after the answer was spoken. When it does, the speaker is told, as a
quiet note, what the card shows, so a follow-up ("what's the third one?", "and the one below it?") is
answered from what the caller is looking at. The note is not for reading out loud; the answer the speaker
already gave said a card was coming.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from libs.logging.logging import get_logger

from control_plane.features.voice.plugins.base import CallScope, VoicePlugin

logger = get_logger(__name__)

NOTE = (
    "A card is now on the caller's screen. It shows: {summary} "
    "Do not read it out or announce it again; use it only if the caller asks about it."
)


class _Watcher:
    """Tells the speaker about each card that finishes; never resolves, never fails the call."""

    def __init__(self, think: Any) -> None:
        self._think = think
        self.future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._tasks: set[asyncio.Task] = set()

    def observe(self, item: Any) -> None:
        if (
            not isinstance(item, dict)
            or item.get("event_type") != "adaptive_background"
        ):
            return
        summary = str(item.get("summary") or "").strip()
        if item.get("state") != "done" or not summary or self._think is None:
            return
        task = asyncio.ensure_future(self._tell(NOTE.format(summary=summary)))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _tell(self, text: str) -> None:
        try:
            await self._think(text)
        except Exception as error:
            logger.debug("[card_aware] could not tell the speaker: %s", error)

    def cancel(self) -> None:
        """The delegation's answer was given; the note about a card still coming is kept."""


class CardAware(VoicePlugin):
    name = "card_aware"

    def observer(self, call: CallScope, delegation: Any) -> Optional[_Watcher]:
        return _Watcher(getattr(delegation, "think", None))


__all__ = ["CardAware", "NOTE"]
