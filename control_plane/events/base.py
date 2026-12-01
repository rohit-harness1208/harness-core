"""Event: a small, frozen note that something happened, with the IDs involved.

Each feature defines its events in its own ``domain/events.py`` by subclassing
``Event`` as a frozen dataclass and setting ``name`` (and ``queue`` when the
event travels through SQS). The message methods give a plain shape; an event
that must keep an existing queue format overrides them.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Self


@dataclasses.dataclass(frozen=True)
class Event:
    """Base class for every event.

    ``name`` identifies the event type. ``queue`` is the logical queue the
    event travels on (a key of ``EventSettings.queue_urls()``); ``None`` means
    it is delivered in-process only.
    """

    name: ClassVar[str]
    queue: ClassVar[str | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "name", None):
            raise TypeError(f"{cls.__name__} must set a class-level name")

    def to_message(self) -> dict[str, Any]:
        """The message body sent on the queue."""
        return {"event_type": self.name, **dataclasses.asdict(self)}

    def message_attributes(self) -> dict[str, Any] | None:
        """Plain values sent alongside the body (SQS message attributes), if any."""
        return None

    @classmethod
    def matches(cls, body: dict[str, Any]) -> bool:
        """Whether a message body read from this event's queue is this event."""
        return body.get("event_type") == cls.name

    @classmethod
    def from_message(cls, body: dict[str, Any]) -> Self:
        """Rebuild the event from a message body that ``matches``."""
        names = {field.name for field in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in body.items() if key in names})
