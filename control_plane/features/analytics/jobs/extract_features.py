"""Re-run feature extraction after a post-call is submitted.

Copy of the ``feature_extraction_only`` branch of
``VapiEndOfCallWebhookProcessor.handle_message``
(processors/vapi_processors/vapi_end_of_call_webhook_processor.py) and its
error handling, minus the SQS parts (JSON decoding, message id), which belong
to the worker that reads the queue.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from libs.logging.logging import get_logger

from control_plane.events.processor_errors import capture_processor_error
from control_plane.features.call_logging import PostCallSubmitted

logger = get_logger(__name__)

# (session_id, tenant_id); process_feature_extraction_only today.
FeatureExtractor = Callable[[str, str], Awaitable[None]]


class ExtractFeatures:
    """Subscriber to ``PostCallSubmitted``.

    A ``TimeoutError`` is captured and raised so the message is retried, as
    today. Every other error is captured and swallowed, as today, so the
    message is not retried.
    """

    def __init__(self, extractor: FeatureExtractor, default_tenant: str = ""):
        self._extract = extractor
        # The old consumer falls back to the TENANT_NAME env var.
        self._default_tenant = default_tenant

    async def __call__(self, event: PostCallSubmitted) -> None:
        receive_time = time.time()
        try:
            session_id = event.session_id
            tenant_id = event.tenant_id or self._default_tenant
            logger.info(f"[feature_extraction_only] Received for session={session_id}")
            await self._extract(session_id, tenant_id)
            logger.info(
                f"[feature_extraction_only] Done for session={session_id} "
                f"duration={time.time() - receive_time:.3f}s"
            )
        except TimeoutError:
            call_id = "unknown"
            logger.error(
                f"Timed out processing end-of-call webhook for call_id: {call_id}. "
                f"Message will be retried via SQS."
            )
            capture_processor_error(
                TimeoutError(f"Processing timed out for call_id: {call_id}"),
                call_id=call_id,
                processor_name="vapi_eoc",
                error_type="timeout",
                additional_context={"error_message": "run_coroutine timeout"},
            )
            raise  # so the worker does NOT delete the message and SQS retries
        except Exception as e:
            logger.error(f"Failed to process end-of-call webhook: {e}")
            capture_processor_error(
                e,
                call_id="unknown",
                processor_name="vapi_eoc",
                error_type="processing_error",
                additional_context={"error_message": str(e)},
            )
