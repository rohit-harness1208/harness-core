"""Accept a VAPI / voice-vendor webhook: store end-of-call reports in S3 and queue
a reference, queue the rest.

Copied from ``vapi/services/vapi_webhook.py``. Changes: failures are
``VoiceRequestError`` (same status and detail; the route answers with the same
``HTTPException``); the queue URLs are Settings, read raw like the old
``os.getenv``; the S3 storage is this feature's copy.
"""

import json
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from libs.aws.sqs import SQSBatcher, create_message_attributes, get_sqs_client
from libs.data_models.vapi_webhook_model import WebhookPayload
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.features.voice.domain.errors import VoiceRequestError
from control_plane.features.voice.services.webhook_s3_storage import (
    VapiWebhookS3Service,
)

logger = get_logger(__name__)

SQS_PAYLOAD_SIZE_THRESHOLD = 900_000


class VapiWebhookService:
    # Global batchers for different queues
    _webhook_batcher = None
    _end_of_call_batcher = None

    @staticmethod
    async def handle_vapi_webhook(
        payload: WebhookPayload, request: Optional[Any] = None
    ) -> str:
        """
        Handle VAPI webhook processing.

        Args:
            payload: Validated webhook payload
            request: FastAPI request object for logging context

        Returns:
            Success message

        Raises:
            VoiceRequestError: If processing fails
        """
        try:
            webhook_data = payload.dict()

            # Detect which provider sent this webhook
            provider = "unknown"
            if request:
                acme_source = request.headers.get("X-acme-Source")
                provider = "voice-vendor" if acme_source == "vox" else "vapi"

            # Extract identifiers
            org_id = VapiWebhookService.extract_org_id(webhook_data)
            message_type = webhook_data.get("message", {}).get("type", "unknown")

            # Route to appropriate queue based on message type
            if message_type == "end-of-call-report":
                # Store in S3 and send reference for end-of-call messages
                queue_url = get_settings().voice.end_of_call_queue_url
                if not queue_url:
                    logger.error(
                        "AWS_SQS_VAPI_END_OF_WEBHOOK_QUEUE_URL environment variable not configured"
                    )
                    raise VoiceRequestError(
                        status_code=500,
                        detail="End-of-call webhook processing not configured",
                    )

                # Store webhook in S3 and create reference payload
                print("request to store_and_create_reference")
                reference_payload = VapiWebhookS3Service.store_and_create_reference(
                    webhook_data
                )
                print("created reference_payload")

                # Send reference to SQS instead of full payload
                print("publishing to s3 publish_s3_reference_to_sqs")
                await VapiWebhookService.publish_s3_reference_to_sqs(
                    reference_payload,
                    org_id,
                    queue_url,
                    message_type,
                    provider=provider,
                )
                print("done publish_s3_reference_to_sqs")

                logger.debug(
                    "Stored end-of-call-report in S3 and sent reference to queue",
                    extra={"org_id": org_id},
                )
            else:
                # Route to regular webhook queue with full payload
                queue_url = get_settings().voice.webhook_queue_url
                if not queue_url:
                    logger.error(
                        "AWS_SQS_VAPI_WEBHOOK_QUEUE_URL environment variable not configured"
                    )
                    raise VoiceRequestError(
                        status_code=500, detail="Webhook processing not configured"
                    )

                payload_size = len(json.dumps(webhook_data).encode("utf-8"))

                if payload_size > SQS_PAYLOAD_SIZE_THRESHOLD:
                    logger.info(
                        f"Webhook payload too large ({payload_size} bytes), "
                        f"offloading to S3",
                        extra={
                            "org_id": org_id,
                            "message_type": message_type,
                            "payload_size": payload_size,
                        },
                    )
                    reference_payload = VapiWebhookS3Service.store_and_create_reference(
                        webhook_data
                    )
                    await VapiWebhookService.publish_s3_reference_to_sqs(
                        reference_payload,
                        org_id,
                        queue_url,
                        message_type,
                        provider=provider,
                    )
                else:
                    await VapiWebhookService.publish_to_sqs_batch(
                        webhook_data, org_id, queue_url, message_type, provider=provider
                    )

                logger.debug(
                    f"Routing {message_type} to regular webhook queue",
                    extra={"org_id": org_id},
                )

            # Log success
            request_id = (
                getattr(request.state, "request_id", "unknown")
                if request
                else "unknown"
            )
            logger.debug(
                "Successfully queued VAPI webhook",
                extra={
                    "org_id": org_id,
                    "request_id": request_id,
                },
            )

            return "Successfully queued for processing"

        except VoiceRequestError:
            raise
        except Exception as e:
            logger.error(f"Failed to process VAPI webhook: {str(e)}")
            raise VoiceRequestError(status_code=500, detail="Failed to process webhook")

    @staticmethod
    def extract_org_id(webhook_data: Dict[str, Any]) -> str:
        """Extract organization ID from webhook payload."""
        try:
            org_id = webhook_data.get("message", {}).get("call", {}).get("orgId")
            return org_id if org_id else "unknown"
        except Exception:
            return "unknown"

    @staticmethod
    async def get_or_create_batcher(
        queue_url: str, is_end_of_call: bool = False
    ) -> SQSBatcher:
        """Get or create SQS batcher for the given queue."""
        if is_end_of_call:
            if VapiWebhookService._end_of_call_batcher is None:
                VapiWebhookService._end_of_call_batcher = SQSBatcher(
                    queue_url=queue_url, max_batch_size=10, max_wait_time=10.0
                )
            return VapiWebhookService._end_of_call_batcher
        else:
            if VapiWebhookService._webhook_batcher is None:
                VapiWebhookService._webhook_batcher = SQSBatcher(
                    queue_url=queue_url, max_batch_size=10, max_wait_time=10.0
                )
            return VapiWebhookService._webhook_batcher

    @staticmethod
    async def publish_to_sqs_batch(
        webhook_data: Dict[str, Any],
        org_id: str,
        queue_url: str,
        message_type: str,
        provider: str = "vapi",
    ) -> None:
        """Publish webhook data to SQS queue using batching."""
        try:
            # Create message attributes
            message_attributes = create_message_attributes(
                webhook_type=provider,
                org_id=org_id,
                message_type=message_type,
                received_at=datetime.now(timezone.utc),
            )

            # Get appropriate batcher
            is_end_of_call = message_type == "end-of-call-report"
            batcher = await VapiWebhookService.get_or_create_batcher(
                queue_url, is_end_of_call
            )

            # Add message to batch
            await batcher.add_message(
                message_body=webhook_data, message_attributes=message_attributes
            )

            logger.debug(
                "Added message to SQS batch",
                extra={
                    "org_id": org_id,
                    "message_type": message_type,
                    "is_end_of_call": is_end_of_call,
                },
            )

        except Exception as e:
            logger.error(f"Failed to add message to SQS batch: {e}")
            raise

    @staticmethod
    async def publish_s3_reference_to_sqs(
        reference_payload: Dict[str, Any],
        org_id: str,
        queue_url: str,
        message_type: str,
        provider: str = "vapi",
    ) -> None:
        """Publish S3 reference payload to SQS queue for end-of-call messages."""
        try:
            # Create message attributes
            message_attributes = create_message_attributes(
                webhook_type=provider,
                org_id=org_id,
                message_type=message_type,
                received_at=datetime.now(timezone.utc),
            )

            # Send reference payload to SQS queue
            response = await get_sqs_client().send_message(
                queue_url=queue_url,
                message_body=reference_payload,
                message_attributes=message_attributes,
            )

            logger.debug(
                "Published S3 reference to SQS",
                extra={
                    "message_id": response["MessageId"],
                    "org_id": org_id,
                    "message_type": message_type,
                },
            )

        except Exception as e:
            logger.error(f"Failed to publish S3 reference to SQS: {e}")
            raise

    @staticmethod
    async def publish_to_sqs(
        webhook_data: Dict[str, Any], org_id: str, queue_url: str
    ) -> None:
        """Publish webhook data to SQS queue (legacy method - kept for compatibility)."""
        try:
            # Create message attributes
            message_attributes = create_message_attributes(
                webhook_type="vapi",
                org_id=org_id,
                received_at=datetime.now(timezone.utc),
            )

            # Send to SQS queue (standard queue)
            response = await get_sqs_client().send_message(
                queue_url=queue_url,
                message_body=webhook_data,
                message_attributes=message_attributes,
            )

            logger.debug(
                "Published message to SQS",
                extra={
                    "message_id": response["MessageId"],
                    "org_id": org_id,
                },
            )

        except Exception as e:
            logger.error(f"Failed to publish message to SQS: {e}")
            raise

    @staticmethod
    async def flush_batchers():
        """Flush all message batchers to ensure immediate delivery."""
        try:
            if VapiWebhookService._webhook_batcher:
                await VapiWebhookService._webhook_batcher.flush()
            if VapiWebhookService._end_of_call_batcher:
                await VapiWebhookService._end_of_call_batcher.flush()
            logger.debug("Flushed all SQS batchers")
        except Exception as e:
            logger.error(f"Failed to flush SQS batchers: {e}")
            raise

    @staticmethod
    async def close_batchers():
        """Close all message batchers and send remaining messages."""
        try:
            if VapiWebhookService._webhook_batcher:
                await VapiWebhookService._webhook_batcher.close()
                VapiWebhookService._webhook_batcher = None
            if VapiWebhookService._end_of_call_batcher:
                await VapiWebhookService._end_of_call_batcher.close()
                VapiWebhookService._end_of_call_batcher = None
            logger.debug("Closed all SQS batchers")
        except Exception as e:
            logger.error(f"Failed to close SQS batchers: {e}")
            raise
