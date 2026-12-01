"""Cards and status lines of the agent's work during a voice call, shown on the chat screen.

The agent that answers a voice delegation runs in a session of its own, so its events reach
no one. A card (or a change to one) it builds is meant to be seen, so the call forwards just
those events to the call's session stream, tagged with the call, where the chat screen shows
them. Everything else the run does stays private to the run.
"""

from __future__ import annotations

from typing import Any

from libs.logging.logging import get_logger

logger = get_logger(__name__)

#: the run's events the chat screen renders: cards and their closing, and the status line of the work
CARD_EVENTS = frozenset(
    {"ui_artifact", "ui_artifact_closed", "html_card", "adaptive_status"}
)


class CardRelay:
    """``store`` is the session store (``publish``, and the execution state that decides
    whether a session streams: a call is not a chat run, so the relay opens it)."""

    def __init__(self, store: Any, session_id: str, call_id: str) -> None:
        self._store = store
        self._session = session_id
        self._call = call_id

    async def _stream_on(self) -> None:
        """The store only streams a session while an execution is open on it; the call's
        session has none until a card needs to be shown (``end`` closes it)."""
        opened = getattr(self._store, "is_execution_active", None)
        start = getattr(self._store, "start_execution", None)
        if opened is None or start is None:
            return
        if not await opened(self._session):
            await start(self._session)

    async def end(self) -> None:
        """The call is over: stop streaming its session."""
        complete = getattr(self._store, "complete_execution", None)
        if complete is not None:
            await complete(self._session)

    async def observe(self, item: Any) -> None:
        """One event of the agent's run (the orchestration's ``on_event``)."""
        if not isinstance(item, dict) or item.get("event_type") not in CARD_EVENTS:
            return
        logger.debug(
            "[card_relay] %s -> chat %s", item.get("event_type"), self._session
        )
        await self._stream_on()
        await self._store.publish(
            self._session,
            {**item, "session_id": self._session, "voice_call": self._call},
        )


__all__ = ["CARD_EVENTS", "CardRelay"]
