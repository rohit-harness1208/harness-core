# UNUSED: no callers on dev as of 2026-11-03; nothing starts this processor.
"""
VAPI Redis End-of-Call Processor

Subscribes to Redis pub/sub pattern vox:end_of_call:* as a fallback/parallel
path to the VAPI HTTP POST webhook. Handles the same end-of-call JSON payload,
avoiding HTTP timeout issues on the VAPI side.

Copied from ``processors/vapi_processors/vapi_redis_eoc_processor.py``. Changes:
it processes reports with this feature's ``end_of_call`` and reports errors with
``control_plane.events``' copy of ``capture_processor_error``; the import-time
``dotenv.load_dotenv()`` is not copied.
"""

import json
import time

from libs.logging.logging import get_logger
from libs.sentry import add_breadcrumb

from control_plane.events.processor_errors import capture_processor_error
from control_plane.features.voice.services.end_of_call import (
    process_end_of_call_report,
)

logger = get_logger(__name__)

_CHANNEL_PATTERN = "vox:end_of_call:*"


class VapiRedisEocProcessor:
    """
    Listens on Redis pub/sub pattern vox:end_of_call:* and processes
    end-of-call reports identically to VapiEndOfCallWebhookProcessor,
    but without the VAPI HTTP POST timeout risk.
    """

    def __init__(self, redis_url: str):
        self.redis_url = redis_url

    async def start_async(self):
        """Subscribe to Redis and process end-of-call messages indefinitely."""
        import redis.asyncio as aioredis

        logger.info(f"Starting Redis EOC processor, subscribing to {_CHANNEL_PATTERN}")

        r = aioredis.from_url(self.redis_url)
        pubsub = r.pubsub()
        await pubsub.psubscribe(_CHANNEL_PATTERN)

        try:
            async for message in pubsub.listen():
                if message["type"] != "pmessage":
                    continue
                await self._handle_message(message)
        finally:
            await pubsub.punsubscribe(_CHANNEL_PATTERN)
            await r.aclose()

    async def _handle_message(self, message: dict):
        receive_time = time.time()
        call_id = "unknown"
        try:
            data = message["data"]
            if isinstance(data, bytes):
                data = data.decode("utf-8")

            webhook_data = json.loads(data)
            call_id = (
                webhook_data.get("message", {}).get("call", {}).get("id", "unknown")
            )
            channel = (message.get("channel") or b"").decode("utf-8", errors="replace")

            logger.info(
                f"[redis-eoc] Received end-of-call call_id={call_id} channel={channel}"
            )
            add_breadcrumb(
                message=f"Redis EOC received for call_id={call_id}",
                category="webhook_processing",
                level="info",
                data={"call_id": call_id, "channel": channel},
            )

            processing_start = time.time()
            await process_end_of_call_report(webhook_data, call_id)
            processing_duration = time.time() - processing_start

            logger.info(
                f"[redis-eoc] Processing complete: {processing_duration:.3f}s "
                f"for call_id={call_id}, total={time.time() - receive_time:.3f}s"
            )

        except json.JSONDecodeError as e:
            logger.error(f"[redis-eoc] Failed to parse JSON: {e}")
            capture_processor_error(
                e,
                call_id=call_id,
                processor_name="vapi_redis_eoc",
                error_type="json_decode",
                additional_context={"data_preview": str(message.get("data", ""))[:500]},
            )
        except Exception as e:
            logger.error(f"[redis-eoc] Failed to process end-of-call: {e}")
            capture_processor_error(
                e,
                call_id=call_id,
                processor_name="vapi_redis_eoc",
                error_type="processing_error",
                additional_context={"error_message": str(e)},
            )
