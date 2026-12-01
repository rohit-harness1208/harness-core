"""How an event travels from ``publish`` to its handlers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING

from libs.aws.sqs import SQSClient, create_message_attributes, get_sqs_client
from libs.logging.logging import get_logger

from control_plane.config import EventSettings
from control_plane.events.base import Event

if TYPE_CHECKING:
    from control_plane.events.bus import EventBus

logger = get_logger(__name__)


class UnknownQueue(LookupError):
    """An event names a logical queue that has no URL setting."""


class Transport(ABC):
    """Carries a published event towards its handlers."""

    @abstractmethod
    async def send(self, event: Event) -> None: ...


class InProcessTransport(Transport):
    """Calls the bus's handlers right away, in this process."""

    def __init__(self, bus: EventBus):
        self._bus = bus

    async def send(self, event: Event) -> None:
        await self._bus.deliver(event)


class SqsTransport(Transport):
    """Sends each event to the SQS queue its ``queue`` names.

    Uses the generic ``libs.aws`` client, so the wire format (JSON body with
    ``sent_at``, Sentry trace attributes) is the same as every other send. A
    queue without a URL is skipped with a warning, as the old senders do.
    Send errors are raised; the publisher decides what a failed send means.
    """

    def __init__(
        self,
        queue_urls: Mapping[str, str | None],
        client: SQSClient | None = None,
    ):
        self._queue_urls = dict(queue_urls)
        self._client = client

    @classmethod
    def from_settings(
        cls, settings: EventSettings, client: SQSClient | None = None
    ) -> SqsTransport:
        return cls(settings.queue_urls(), client)

    async def send(self, event: Event) -> None:
        if event.queue not in self._queue_urls:
            raise UnknownQueue(
                f"{event.name} names queue {event.queue!r}; "
                f"known: {', '.join(sorted(self._queue_urls))}"
            )
        queue_url = self._queue_urls[event.queue]
        if not queue_url:
            logger.warning(
                f"Queue {event.queue!r} not configured, skipping {event.name} publish"
            )
            return
        attributes = event.message_attributes()
        client = self._client or get_sqs_client()
        await client.send_message(
            queue_url=queue_url,
            message_body=event.to_message(),
            message_attributes=(
                create_message_attributes(**attributes) if attributes else None
            ),
        )
