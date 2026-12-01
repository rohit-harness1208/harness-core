"""Archive every VAPI webhook from the webhook queue in S3.

Copied from ``processors/vapi_processors/vapi_webhook_processor.py``
(``VapiWebhookProcessor``). Changes:

- A raw job's handler (``archive_vapi_webhook`` in wiring.py) instead of an
  SQS consumer class: it takes the queue message (``Body``, ``MessageId``) and,
  like the old ``handle_message``, never raises, so every message is deleted.
  The S3 write runs in a thread, as the old consumer thread did.
- The bucket and region come from Settings (raw, old defaults), read when the
  handler is built (the old processor read them at construction).
- The import-time ``dotenv.load_dotenv()`` is not copied (Settings reads the
  environment).
"""

import asyncio
import json
from datetime import datetime
from typing import Any, Optional

import boto3
from libs.logging.logging import get_logger
from libs.sentry import capture_exception

from control_plane.config import get_settings

logger = get_logger(__name__)


class ArchiveWebhook:
    def __init__(
        self, bucket_name: Optional[str] = None, region: Optional[str] = None
    ) -> None:
        voice = get_settings().voice
        self.s3_client = None
        self.bucket_name = (
            bucket_name if bucket_name is not None else voice.webhook_bucket
        )
        self.region = region if region is not None else voice.aws_region

    @property
    def s3(self):
        """Get S3 client with lazy initialization."""
        if self.s3_client is None:
            self.s3_client = boto3.client("s3", region_name=self.region)
        return self.s3_client

    def _is_s3_reference(self, webhook_data: dict) -> bool:
        """Check if the parsed payload is an S3 reference rather than a full webhook."""
        return "webhook_reference" in webhook_data

    async def __call__(self, message: dict[str, Any]) -> None:
        """Handle incoming webhook message - log it and store in S3."""
        try:
            # Blocking S3 call, in a thread (the old consumer ran in its own).
            await asyncio.to_thread(
                self.push_to_s3, message.get("Body"), message.get("MessageId")
            )
        except Exception as e:
            logger.error(f"Failed to store webhook in S3: {e}")

    def push_to_s3(self, webhook_body: str, message_id: str):
        """Push webhook to S3 with key structure: BUCKET_NAME/org_id/call_id/raw/message.timestamp-message.type-message.status"""
        if not self.bucket_name:
            logger.warning(
                "AWS_S3_VAPI_WEBHOOK_BUCKET not configured, skipping S3 storage"
            )
            return

        try:
            webhook_data = json.loads(webhook_body)

            if self._is_s3_reference(webhook_data):
                webhook_ref = webhook_data["webhook_reference"]
                ref_meta = webhook_ref.get("metadata", {})
                logger.debug(
                    f"Received S3 reference for call_id: {ref_meta.get('call_id', 'unknown')}, "
                    f"type: {ref_meta.get('message_type', 'unknown')} — "
                    f"already stored at s3://{webhook_ref.get('s3_bucket')}/{webhook_ref.get('s3_key')}, skipping"
                )
                return

            message_data = webhook_data.get("message", {})
            call_data = message_data.get("call", {})

            org_id = call_data.get("orgId", "unknown")
            call_id = call_data.get("id", "unknown")
            timestamp = message_data.get(
                "timestamp", int(datetime.now().timestamp() * 1000)
            )
            message_type = message_data.get("type", "unknown")
            status = message_data.get("status", "unknown")

            s3_key = f"{org_id}/{call_id}/raw/{timestamp}-{message_type}-{status}.json"

            self.s3.put_object(
                Bucket=self.bucket_name,
                Key=s3_key,
                Body=webhook_body,
                ContentType="application/json",
                Metadata={
                    "message_id": message_id,
                    "org_id": org_id,
                    "call_id": call_id,
                    "message_type": message_type,
                    "status": status,
                },
            )

            logger.debug(f"Stored webhook in S3: s3://{self.bucket_name}/{s3_key}")

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse webhook JSON: {e}")
            capture_exception(
                e,
                tags={
                    "component": "vapi_webhook_processor",
                    "error_type": "json_decode",
                },
                extra={"webhook_body": webhook_body[:500], "message_id": message_id},
            )
        except Exception as e:
            logger.error(f"Failed to store in S3: {e}")
            capture_exception(
                e,
                tags={
                    "component": "vapi_webhook_processor",
                    "error_type": "s3_storage",
                },
                extra={"message_id": message_id, "bucket": self.bucket_name},
            )
            raise
