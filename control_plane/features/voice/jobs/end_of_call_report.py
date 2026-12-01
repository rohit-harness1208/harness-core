"""Process a VAPI end-of-call report from the end-of-call queue.

Copy of the report branch of ``VapiEndOfCallWebhookProcessor.handle_message``
(processors/vapi_processors/vapi_end_of_call_webhook_processor.py). The queue
also carries the ``PostCallSubmitted`` event, so this runs as the queue's
handler for messages that aren't events. Broken JSON is handled by the queue
reader before this is called.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from libs.logging.logging import get_logger

from control_plane.events.processor_errors import capture_processor_error

logger = get_logger(__name__)

# (body, message_id, processor_name=...) -> (webhook_data, parsed_data); sync.
FetchReport = Callable[..., tuple[dict[str, Any], dict[str, Any]]]
# (webhook_data, call_id); process_end_of_call_report today.
ProcessReport = Callable[[dict[str, Any], str], Awaitable[None]]


class EndOfCallReport:
    """Fetch the report from S3 and process it.

    A ``TimeoutError`` is captured and raised so the message is retried, as
    today. Every other error is captured and swallowed, as today.
    """

    def __init__(self, fetch: FetchReport, process: ProcessReport):
        self._fetch = fetch
        self._process = process

    async def __call__(self, message: dict[str, Any]) -> None:
        receive_time = time.time()
        message_id = message.get("MessageId")
        parsed_data: dict[str, Any] | None = None
        try:
            # Fetch webhook data from S3 reference (blocking, so in a thread)
            s3_start = time.time()
            webhook_data, parsed_data = await asyncio.to_thread(
                self._fetch,
                message.get("Body", ""),
                message_id,
                processor_name="vapi-eoc",
            )
            s3_duration = time.time() - s3_start
            call_id = parsed_data.get("call_id", "unknown")
            logger.info(f"S3 fetch time: {s3_duration:.3f}s for call_id: {call_id}")

            # Calculate queue latency if timestamp exists
            sent_at = webhook_data.get("sent_at")
            if sent_at:
                queue_latency = receive_time - sent_at
                logger.info(
                    f"SQS queue latency: {queue_latency:.3f}s for call_id: {call_id}"
                )

            logger.info(f"Received end-of-call webhook message for call_id: {call_id}")

            # Process end-of-call report and save runs
            processing_start = time.time()
            await self._process(webhook_data, call_id)
            processing_duration = time.time() - processing_start
            logger.info(
                f"End-of-call processing time: {processing_duration:.3f}s "
                f"for call_id: {call_id}"
            )

            total_duration = time.time() - receive_time
            logger.info(f"Total processing time: {total_duration:.3f}s for session id")

        except TimeoutError:
            call_id = (parsed_data or {}).get("call_id", "unknown")
            logger.error(
                f"Timed out processing end-of-call webhook for call_id: {call_id}. "
                f"Message will be retried via SQS."
            )
            capture_processor_error(
                TimeoutError(f"Processing timed out for call_id: {call_id}"),
                call_id=call_id,
                processor_name="vapi_eoc",
                error_type="timeout",
                message_id=message_id,
                additional_context={"error_message": "run_coroutine timeout"},
            )
            raise  # so the reader does NOT delete the message and SQS retries
        except Exception as e:
            logger.error(f"Failed to process end-of-call webhook: {e}")
            call_id = (parsed_data or {}).get("call_id", "unknown")
            capture_processor_error(
                e,
                call_id=call_id,
                processor_name="vapi_eoc",
                error_type="processing_error",
                message_id=message_id,
                additional_context={"error_message": str(e)},
            )
