"""The event bus: features publish events, other features subscribe to them.

Publishers never call subscribers directly. ``publish`` hands the event to a
transport: events without a ``queue`` are delivered in-process at once; queued
events go to the queue transport, and the worker that reads the queue turns
each message back into an event with ``decode`` and calls ``deliver``.

A bus built without a queue transport delivers every event in-process, which
is what tests use.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from control_plane.events.base import Event
from control_plane.events.transports import InProcessTransport, Transport

E = TypeVar("E", bound=Event)
Handler = Callable[[E], Awaitable[None]]


class DuplicateSubscriber(ValueError):
    """The same handler was subscribed to the same event type twice."""


class EventBus:
    def __init__(self, queue_transport: Transport | None = None):
        self._handlers: dict[type[Event], list[Handler[Any]]] = {}
        self._in_process = InProcessTransport(self)
        self._queue_transport = queue_transport or self._in_process

    def subscribe(self, event_type: type[E], handler: Handler[E]) -> None:
        handlers = self._handlers.setdefault(event_type, [])
        if handler in handlers:
            raise DuplicateSubscriber(
                f"{handler!r} is already subscribed to {event_type.__name__}"
            )
        handlers.append(handler)

    def handlers(self, event_type: type[Event]) -> list[Handler[Any]]:
        return list(self._handlers.get(event_type, ()))

    async def publish(self, event: Event) -> None:
        transport = self._in_process if event.queue is None else self._queue_transport
        await transport.send(event)

    async def deliver(self, event: Event) -> None:
        """Call every handler of the event's type.

        Every handler runs even if an earlier one fails. A single failure is
        re-raised as is (so the worker leaves the message for SQS to retry);
        several are raised together as an ``ExceptionGroup``.
        """
        errors: list[Exception] = []
        for handler in self.handlers(type(event)):
            try:
                await handler(event)
            except Exception as error:
                errors.append(error)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup(f"{event.name} handlers failed", errors)

    def decode(self, queue: str, body: str | dict[str, Any]) -> Event | None:
        """The subscribed event a message read from ``queue`` carries, if any.

        ``None`` means the message is not one of the subscribed events (a queue
        can also carry other messages, e.g. VAPI end-of-call reports).
        """
        data = json.loads(body) if isinstance(body, str) else body
        if not isinstance(data, dict):
            return None
        for event_type in self._handlers:
            if event_type.queue == queue and event_type.matches(data):
                return event_type.from_message(data)
        return None
