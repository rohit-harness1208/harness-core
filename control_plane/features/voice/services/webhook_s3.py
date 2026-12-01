"""
S3 storage layer for raw VAPI webhook payloads.
Handles parsing, key construction, and persistence of incoming webhook messages.

Copied from ``processors/vapi_processors/webhook_s3.py``. Changes: the bucket
and region come from Settings (raw, old defaults); the S3 reference is read by
this feature's copy of ``VapiWebhookS3Service``.
"""

import json
from datetime import datetime

import boto3
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.features.voice.services.webhook_s3_storage import (
    VapiWebhookS3Service,
)

logger = get_logger(__name__)


def _safe_value(value, default: str = "unknown") -> str:
    """Return a string value safe for S3 metadata and key segments."""
    if value is None or value == "":
        return default
    return str(value)


def get_s3_client():
    """Get S3 client with lazy initialization."""
    return boto3.client("s3", region_name=get_settings().voice.aws_region)


def parse_webhook_data(webhook_body: str) -> dict:
    """Parse webhook JSON and extract common fields."""
    webhook_data = json.loads(webhook_body)
    message_data = webhook_data.get("message", {})
    call_data = message_data.get("call") or webhook_data.get("call") or {}
    return {
        "webhook_data": webhook_data,
        "message_data": message_data,
        "call_data": call_data,
        "org_id": _safe_value(call_data.get("orgId")),
        "call_id": _safe_value(call_data.get("id")),
        "timestamp": message_data.get("timestamp")
        or int(datetime.now().timestamp() * 1000),
        "message_type": _safe_value(message_data.get("type")),
        "status": _safe_value(message_data.get("status")),
    }


def build_s3_key(
    org_id: str,
    call_id: str,
    folder: str,
    timestamp: int,
    message_type: str,
    status: str = None,
) -> str:
    """Build S3 key with consistent structure."""
    if status and status != "unknown":
        return f"{org_id}/{call_id}/{folder}/{timestamp}-{message_type}-{status}.json"
    return f"{org_id}/{call_id}/{folder}/{timestamp}-{message_type}.json"


def store_in_s3(
    bucket_name: str,
    s3_key: str,
    webhook_body: str,
    message_id: str,
    parsed_data: dict,
    processor_name: str = "vapi",
) -> None:
    """Store webhook data in S3."""
    if not bucket_name:
        logger.warning(
            f"AWS_S3_VAPI_WEBHOOK_BUCKET not configured, skipping S3 storage for {processor_name}"
        )
        return

    s3_client = get_s3_client()
    s3_client.put_object(
        Bucket=bucket_name,
        Key=s3_key,
        Body=webhook_body,
        ContentType="application/json",
        Metadata={
            "message_id": _safe_value(message_id),
            "org_id": _safe_value(parsed_data["org_id"]),
            "call_id": _safe_value(parsed_data["call_id"]),
            "message_type": _safe_value(parsed_data["message_type"]),
            "status": _safe_value(parsed_data.get("status")),
            "processor": _safe_value(processor_name),
        },
    )
    logger.debug(
        f"[{processor_name.upper()}] Stored webhook in S3: s3://{bucket_name}/{s3_key} "
        f"for call id {parsed_data['call_id']}"
    )


def handle_webhook_message(
    message_body: str,
    message_id: str,
    folder: str = "raw",
    processor_name: str = "vapi",
) -> dict:
    """Parse incoming webhook, build S3 key, and store. Returns parsed_data."""
    bucket_name = get_settings().voice.webhook_bucket
    try:
        parsed_data = parse_webhook_data(message_body)
        s3_key = build_s3_key(
            parsed_data["org_id"],
            parsed_data["call_id"],
            folder,
            parsed_data["timestamp"],
            parsed_data["message_type"],
            parsed_data["status"],
        )
        store_in_s3(
            bucket_name, s3_key, message_body, message_id, parsed_data, processor_name
        )
        return parsed_data
    except json.JSONDecodeError as e:
        logger.error(f"[{processor_name.upper()}] Failed to parse webhook JSON: {e}")
        raise
    except Exception as e:
        logger.error(f"[{processor_name.upper()}] Failed to store in S3: {e}")
        raise


def handle_s3_reference_message(
    reference_message_body: str,
    message_id: str,
    processor_name: str = "vapi-eoc",
) -> tuple:
    """Fetch full webhook payload from S3 using a reference message. Returns (webhook_data, parsed_data)."""
    try:
        webhook_data, parsed_data = (
            VapiWebhookS3Service.fetch_webhook_from_s3_reference(reference_message_body)
        )
        logger.debug(
            f"[{processor_name.upper()}] Retrieved webhook from S3 reference "
            f"for call_id: {parsed_data['call_id']}"
        )
        return webhook_data, parsed_data
    except json.JSONDecodeError as e:
        logger.error(
            f"[{processor_name.upper()}] Failed to parse S3 reference JSON: {e}"
        )
        raise
    except Exception as e:
        logger.error(f"[{processor_name.upper()}] Failed to fetch webhook from S3: {e}")
        raise
