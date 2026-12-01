"""The ``SessionStore`` socket: where a turn's live events go.

A turn publishes its events to the session's stream as they happen; the API
streams them to the browser (SSE) and keeps a run's status and a replay of its
events for clients that connect late. The kernel picks the deployment's store
(``redis_stream``, our Redis streaming bus); every part of the process shares
that one instance.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncGenerator, ClassVar, Dict, Optional


class SessionStore(ABC):
    """Live events per session run, their status and their replay."""

    name: ClassVar[str]

    @abstractmethod
    async def start_execution(self, session_id: str) -> None:
        """A run of the session starts: events are streamed from now on."""

    @abstractmethod
    async def complete_execution(self, session_id: str) -> None:
        """The session's run ended: no more events are streamed."""

    @abstractmethod
    async def publish(self, session_id: str, event_data: Dict[str, Any]) -> None:
        """Send one event to the session's subscribers."""

    @abstractmethod
    def subscribe(self, session_id: str) -> AsyncGenerator[Any, None]:
        """The session's events as they are published (for SSE)."""

    @abstractmethod
    async def handle_session_run_streaming_status(
        self, session_id: str, status: str, run_id: str
    ) -> None:
        """Record a run's status (``streaming``, ``completed``, ``failed``)."""

    @abstractmethod
    async def get_session_run_stream_status(
        self, session_id: str, run_id: str
    ) -> Optional[str]:
        """A run's recorded status."""

    @abstractmethod
    async def get_past_event_for_session_run(
        self, session_id: str, run_id: str
    ) -> Optional[str]:
        """A run's events so far, as a JSON array string (None when none)."""

    @abstractmethod
    async def remove_session_run_from_redis(self, session_id: str, run_id: str) -> None:
        """Forget a finished run's replay and status."""

    @abstractmethod
    async def graceful_shutdown(self) -> None:
        """Ask every subscriber loop to stop (process shutdown)."""


__all__ = ["SessionStore"]
