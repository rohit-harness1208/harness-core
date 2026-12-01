"""
VAPI Webhook S3 Storage Service

Handles S3 storage and retrieval for VAPI webhook data.
Provides utilities for storing webhook payloads and creating reference messages.

Copied from ``libs/vapi_utils/webhook_s3_storage.py``. Changes: the bucket
and region come from Settings (raw, with the old defaults).
"""

import json
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

import boto3
from libs.logging.logging import get_logger

from control_plane.config import get_settings

logger = get_logger(__name__)


class VapiWebhookS3Service:
    """Service for managing VAPI webhook data in S3."""

    _s3_client = None

    @staticmethod
    def _extract_call_data(webhook_data: Dict[str, Any]) -> Dict[str, Any]:
        """Return call metadata from the provider payload shape."""
        message_data = webhook_data.get("message", {})
        message_call_data = message_data.get("call") or {}
        top_level_call_data = webhook_data.get("call") or {}
        return message_call_data or top_level_call_data

    @staticmethod
    def _safe_value(value: Any, default: str = "unknown") -> str:
        """Return a string value safe for S3 metadata and key segments."""
        if value is None or value == "":
            return default
        return str(value)

    @classmethod
    def _safe_field(
        cls, data: Dict[str, Any], key: str, default: str = "unknown"
    ) -> str:
        return cls._safe_value((data or {}).get(key), default)

    @classmethod
    def get_s3_client(cls):
        """Get S3 client with lazy initialization."""
        if cls._s3_client is None:
            cls._s3_client = boto3.client(
                "s3", region_name=get_settings().voice.aws_region
            )
        return cls._s3_client

    @classmethod
    def build_s3_key(cls, webhook_data: Dict[str, Any], message_type: str) -> str:
        """Build S3 key for webhook data storage."""
        message_data = webhook_data.get("message", {})
        call_data = cls._extract_call_data(webhook_data)

        org_id = cls._safe_field(call_data, "orgId")
        call_id = cls._safe_field(call_data, "id")
        timestamp = message_data.get("timestamp") or int(
            datetime.now(timezone.utc).timestamp() * 1000
        )
        status = cls._safe_field(message_data, "status")

        # Use end_of_call folder for end-of-call reports
        folder = "end_of_call" if message_type == "end-of-call-report" else "raw"

        if status and status != "unknown":
            return (
                f"{org_id}/{call_id}/{folder}/{timestamp}-{message_type}-{status}.json"
            )
        else:
            return f"{org_id}/{call_id}/{folder}/{timestamp}-{message_type}.json"

    @classmethod
    def store_webhook_in_s3(cls, webhook_data: Dict[str, Any], s3_key: str) -> None:
        """Store webhook data in S3."""
        bucket_name = get_settings().voice.webhook_bucket
        if not bucket_name:
            logger.error(
                "AWS_S3_VAPI_WEBHOOK_BUCKET environment variable not configured"
            )
            raise Exception("S3 bucket not configured for webhook storage")

        s3_client = cls.get_s3_client()

        # Extract metadata for S3 object
        message_data = webhook_data.get("message", {})
        call_data = cls._extract_call_data(webhook_data)

        s3_client.put_object(
            Bucket=bucket_name,
            Key=s3_key,
            Body=json.dumps(webhook_data),
            ContentType="application/json",
            Metadata={
                "org_id": cls._safe_field(call_data, "orgId"),
                "call_id": cls._safe_field(call_data, "id"),
                "message_type": cls._safe_field(message_data, "type"),
                "status": cls._safe_field(message_data, "status"),
                "webhook_type": "vapi",
            },
        )

        logger.debug(f"Stored webhook in S3: s3://{bucket_name}/{s3_key}")

    @classmethod
    def create_s3_reference_payload(
        cls, webhook_data: Dict[str, Any], s3_key: str
    ) -> Dict[str, Any]:
        """Create lightweight S3 reference payload for SQS."""
        message_data = webhook_data.get("message", {})
        call_data = cls._extract_call_data(webhook_data)

        return {
            "webhook_reference": {
                "s3_bucket": get_settings().voice.webhook_bucket,
                "s3_key": s3_key,
                "metadata": {
                    "call_id": cls._safe_field(call_data, "id"),
                    "org_id": cls._safe_field(call_data, "orgId"),
                    "message_type": cls._safe_field(message_data, "type"),
                    "timestamp": message_data.get("timestamp")
                    or int(datetime.now(timezone.utc).timestamp() * 1000),
                    "webhook_type": "vapi",
                },
            }
        }

    @classmethod
    def fetch_webhook_from_s3_reference(
        cls, reference_message: str
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Fetch webhook data from S3 using reference message.

        Args:
            reference_message: JSON string containing S3 reference

        Returns:
            Tuple of (webhook_data, parsed_metadata)
        """
        try:
            # Parse the reference message
            reference_data = json.loads(reference_message)
            webhook_ref = reference_data.get("webhook_reference", {})

            s3_bucket = webhook_ref.get("s3_bucket")
            s3_key = webhook_ref.get("s3_key")
            metadata = webhook_ref.get("metadata", {})

            if not s3_bucket or not s3_key:
                raise ValueError(
                    "Invalid webhook reference: missing s3_bucket or s3_key"
                )

            # Fetch webhook data from S3
            s3_client = cls.get_s3_client()
            response = s3_client.get_object(Bucket=s3_bucket, Key=s3_key)
            webhook_body = response["Body"].read().decode("utf-8")
            webhook_data = json.loads(webhook_body)

            # Create parsed_data structure similar to handle_webhook_message
            message_data = webhook_data.get("message", {})
            call_data = cls._extract_call_data(webhook_data)

            parsed_data = {
                "webhook_data": webhook_data,
                "message_data": message_data,
                "call_data": call_data,
                "org_id": cls._safe_field(call_data, "orgId"),
                "call_id": cls._safe_field(call_data, "id"),
                "timestamp": message_data.get("timestamp")
                or metadata.get("timestamp")
                or int(datetime.now().timestamp() * 1000),
                "message_type": cls._safe_field(message_data, "type"),
                "status": cls._safe_field(message_data, "status"),
            }

            logger.debug(f"Fetched webhook from S3: s3://{s3_bucket}/{s3_key}")
            return webhook_data, parsed_data

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse reference message JSON: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to fetch webhook from S3: {e}")
            raise

    @classmethod
    def store_and_create_reference(cls, webhook_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Store webhook data in S3 and return reference payload.

        Args:
            webhook_data: Full webhook payload

        Returns:
            Reference payload for SQS
        """
        try:
            message_type = cls._safe_field(webhook_data.get("message", {}), "type")
            s3_key = cls.build_s3_key(webhook_data, message_type)

            # Store in S3
            cls.store_webhook_in_s3(webhook_data, s3_key)

            # Create reference payload
            reference_payload = cls.create_s3_reference_payload(webhook_data, s3_key)

            return reference_payload

        except Exception as e:
            logger.error(f"Failed to store webhook and create reference: {e}")
            raise
