"""Events the agent harness announces."""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
from typing import Any, ClassVar, Self

from control_plane.events import Event


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclasses.dataclass(frozen=True)
class RunCompleted(Event):
    """A chat run finished and was saved.

    Travels on the conversation summary queue in the message format the old
    sender uses (``streaming_execution._publish_to_conversation_summary_queue``):
    camelCase ids, a ``timestamp`` and ``event_type``, plus string attributes.
    """

    name: ClassVar[str] = "run_completed"
    queue: ClassVar[str | None] = "conversation_summary"

    session_id: str
    run_id: str
    occurred_at: datetime = dataclasses.field(default_factory=_now)

    def to_message(self) -> dict[str, Any]:
        return {
            "sessionId": self.session_id,
            "runId": self.run_id,
            "timestamp": self.occurred_at.isoformat(),
            "event_type": self.name,
        }

    def message_attributes(self) -> dict[str, Any]:
        return {
            "event_type": self.name,
            "session_id": self.session_id,
            "run_id": self.run_id,
            "processed_at": self.occurred_at,
        }

    @classmethod
    def from_message(cls, body: dict[str, Any]) -> Self:
        timestamp = body.get("timestamp")
        return cls(
            # The old consumer reads missing ids as "unknown".
            session_id=body.get("sessionId", "unknown"),
            run_id=body.get("runId", "unknown"),
            occurred_at=datetime.fromisoformat(timestamp) if timestamp else _now(),
        )
