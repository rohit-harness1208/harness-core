"""Read one SQS queue: turn each message back into an event and deliver it.

The receiving half of ``SqsTransport``. Copy of the async polling loop of
``NotificationProcessor`` (processors/notification_processors/
notification_processor.py) with the trace and delete rules of
``BaseAsyncProcessor._process_message`` (processors/base_processor.py):

- the handlers finish → the message is deleted;
- a handler raises → the message is kept, so SQS retries it after the
  visibility timeout (and moves it to the dead-letter queue after 3 tries);
- a body that isn't JSON, or isn't one of the queue's events and there is no
  ``on_other`` handler → captured and deleted, as the old processors do.

A queue that also carries messages that aren't events (the VAPI end-of-call
queue) passes ``on_other`` for them. With ``raw`` every message goes to
``on_other`` unread, and the receive also asks for ``ApproximateReceiveCount``
(the notification processors' debug logs read it): for queues whose old
processor parsed the body itself, so a bad body is kept for retry as before.

With ``watchdog_timeout_seconds`` set, a background thread sends SIGTERM to
the process when the poll loop hasn't started a new poll for that long, so
the worker drains and the container restarts (``BaseAsyncProcessor``'s
watchdog). A message that takes longer than the timeout to handle trips it
too, as today.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any

import sentry_sdk
from libs.aws.sqs import SQSClient, _queue_name_from_url, get_sqs_client
from libs.logging.logging import get_logger
from libs.sentry import capture_exception
from libs.sentry.trace_propagation import extract_sentry_trace_from_sqs_message

from control_plane.events.bus import EventBus

logger = get_logger(__name__)

# A raw boto3 message dict: Body, MessageId, ReceiptHandle, MessageAttributes.
Message = dict[str, Any]
OtherHandler = Callable[[Message], Awaitable[None]]

WATCHDOG_CHECK_INTERVAL = 30  # seconds between heartbeat checks


class QueueConsumer:
    def __init__(
        self,
        bus: EventBus,
        queue: str,
        queue_url: str,
        client: SQSClient | None = None,
        *,
        wait_time_seconds: int = 1,
        polling_wait_seconds: float = 0.5,
        visibility_timeout: int | None = None,
        on_other: OtherHandler | None = None,
        watchdog_timeout_seconds: int | None = None,
        raw: bool = False,
    ):
        if raw and on_other is None:
            raise ValueError(f"raw consumer for {queue!r} needs an on_other handler")
        self.queue = queue
        self.queue_url = queue_url
        self._bus = bus
        self._client = client
        self._wait_time_seconds = wait_time_seconds
        self._polling_wait_seconds = polling_wait_seconds
        self._visibility_timeout = visibility_timeout
        self._on_other = on_other
        self._raw = raw
        self._watchdog_timeout = watchdog_timeout_seconds
        self._running = False
        self._last_heartbeat = time.time()
        self._watchdog_thread: threading.Thread | None = None

    @property
    def _sqs(self) -> SQSClient:
        return self._client or get_sqs_client()

    def stop(self) -> None:
        self._running = False

    def _watchdog_loop(self) -> None:
        """If the poll loop hasn't reported a heartbeat for the timeout, it is
        stuck: SIGTERM the process so it drains and the container restarts."""
        while self._running:
            time.sleep(WATCHDOG_CHECK_INTERVAL)
            if not self._running:
                break
            elapsed = time.time() - self._last_heartbeat
            if elapsed > self._watchdog_timeout:
                logger.error(
                    f"[{self.queue}] WATCHDOG: no heartbeat for {elapsed:.0f}s "
                    f"(limit={self._watchdog_timeout}s) — forcing process restart"
                )
                os.kill(os.getpid(), signal.SIGTERM)
                break

    async def run(self) -> None:
        """Poll until ``stop()``. A polling error is captured and retried."""
        self._running = True
        self._last_heartbeat = time.time()
        if self._watchdog_timeout:
            logger.info(
                f"Starting queue consumer: {self.queue} "
                f"(watchdog={self._watchdog_timeout}s)"
            )
            self._watchdog_thread = threading.Thread(
                target=self._watchdog_loop,
                daemon=True,
                name=f"{self.queue}-watchdog",
            )
            self._watchdog_thread.start()
        else:
            logger.info(f"Starting queue consumer: {self.queue} (watchdog=disabled)")
        while self._running:
            self._last_heartbeat = time.time()  # heartbeat on every poll attempt
            try:
                await self.poll_once()
                await asyncio.sleep(self._polling_wait_seconds)
            except Exception as e:
                logger.error(f"Error in {self.queue} consumer polling loop: {e}")
                capture_exception(
                    e,
                    tags={
                        "component": "queue_consumer",
                        "queue": self.queue,
                        "error_type": "polling_error",
                    },
                )
                # Wait before retrying to avoid a tight loop on persistent errors
                await asyncio.sleep(1)
        logger.info(f"Queue consumer stopped: {self.queue}")

    async def poll_once(self) -> int:
        """Receive at most one message and process it; returns how many."""
        params: dict[str, Any] = {
            "QueueUrl": self.queue_url,
            "MaxNumberOfMessages": 1,
            "WaitTimeSeconds": self._wait_time_seconds,
            "MessageAttributeNames": ["All"],
        }
        if self._visibility_timeout is not None:
            params["VisibilityTimeout"] = self._visibility_timeout
        if self._raw:
            params["AttributeNames"] = ["ApproximateReceiveCount"]
        messages = await asyncio.to_thread(
            lambda: self._sqs.client.receive_message(**params).get("Messages", [])
        )
        for message in messages:
            await self._process(message)
        return len(messages)

    async def _process(self, message: Message) -> None:
        # Continue the producer's trace so processing links back into it.
        headers = extract_sentry_trace_from_sqs_message(message)
        transaction = sentry_sdk.continue_trace(
            headers, op="queue.process", name=f"QueueConsumer[{self.queue}]"
        )
        with sentry_sdk.start_transaction(transaction) as txn:
            txn.set_data("messaging.system", "aws_sqs")
            txn.set_data(
                "messaging.destination.name", _queue_name_from_url(self.queue_url)
            )
            txn.set_data("messaging.message.id", message.get("MessageId"))
            try:
                await self._handle(message)
                await self._delete(message)
                txn.set_status("ok")
            except Exception as e:
                txn.set_status("internal_error")
                logger.error(
                    f"Error processing {self.queue} message "
                    f"{message.get('MessageId')}, left for retry: {e}",
                    exc_info=True,
                )

    async def _handle(self, message: Message) -> None:
        if self._raw:
            await self._on_other(message)
            return
        body = message.get("Body", "")
        try:
            event = self._bus.decode(self.queue, body)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse {self.queue} message JSON: {e}")
            self._capture(e, message, "json_decode")
            return
        if event is not None:
            await self._bus.deliver(event)
        elif self._on_other is not None:
            await self._on_other(message)
        else:
            error = ValueError(f"Message on {self.queue} is not a subscribed event")
            logger.error(str(error))
            self._capture(error, message, "unknown_message")

    def _capture(self, error: Exception, message: Message, error_type: str) -> None:
        capture_exception(
            error,
            tags={
                "component": "queue_consumer",
                "queue": self.queue,
                "error_type": error_type,
            },
            extra={
                "message_body": str(message.get("Body", ""))[:500],
                "message_id": message.get("MessageId"),
            },
        )

    async def _delete(self, message: Message) -> None:
        """Delete a message from SQS after processing."""
        try:
            receipt_handle = message.get("ReceiptHandle")
            if receipt_handle:
                await asyncio.to_thread(
                    self._sqs.client.delete_message,
                    QueueUrl=self.queue_url,
                    ReceiptHandle=receipt_handle,
                )
                logger.debug(f"Deleted message {message.get('MessageId')}")
        except Exception as e:
            logger.error(f"Failed to delete message {message.get('MessageId')}: {e}")
