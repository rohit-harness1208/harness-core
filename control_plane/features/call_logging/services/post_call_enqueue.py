# UNUSED: no callers on dev as of 2026-11-03; copied by the copy rule, review after
# the refactor.
"""
Post-Call Enqueue Module

Handles enqueueing post-call submission requests to SQS for processing by the
post-call submission processor.

Copied from ``libs/queue/post_call_enqueue.py``. Changes:
``AWS_SQS_POST_CALL_SUBMISSION_QUEUE_URL`` comes from Settings
``crm.post_call_submission_queue_url``.
"""

import json
import time
import uuid
from typing import Any, Dict, Optional

import boto3
from botocore.exceptions import ClientError
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.events.sentry import inject_sentry_trace_into_sqs_attributes

logger = get_logger(__name__)


class PostCallEnqueue:
    """
    Handles enqueueing post-call submission requests to SQS.
    """

    def __init__(self):
        """Initialize SQS client and queue configuration."""
        self.sqs = boto3.client("sqs")
        self._configured_queue_url = get_settings().crm.post_call_submission_queue_url

        if not self._configured_queue_url:
            # Fallback to queue name resolution for backward compatibility
            self.queue_name = "post-call-submission-queue"
            self._resolved_queue_url = None
        else:
            self._resolved_queue_url = self._configured_queue_url

    @property
    def queue_url(self) -> str:
        """Get the SQS queue URL."""
        if self._configured_queue_url:
            return self._configured_queue_url

        if not self._resolved_queue_url:
            try:
                response = self.sqs.get_queue_url(QueueName=self.queue_name)
                self._resolved_queue_url = response["QueueUrl"]
            except ClientError as e:
                if e.response["Error"]["Code"] == "QueueDoesNotExist":
                    raise ValueError(f"SQS queue '{self.queue_name}' does not exist")
                raise
        return self._resolved_queue_url

    def enqueue_post_call_submission(
        self,
        post_call_data: Dict[str, Any],
        session_id: str,
        run_id: str,
        delay_seconds: int = 0,
        message_group_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Enqueue post-call submission request to SQS.

        Args:
            post_call_data: Post-call data to submit to Crm
            session_id: Session ID for tracking
            run_id: Run ID for tracking
            delay_seconds: Delay before message becomes available (0-900 seconds)
            message_group_id: Message group ID for FIFO queues

        Returns:
            SQS response dictionary

        Raises:
            ValueError: If required parameters are missing
            ClientError: If SQS operation fails
        """
        if not post_call_data:
            raise ValueError("post_call_data is required")

        if not session_id or not run_id:
            raise ValueError("session_id and run_id are required")

        # Create message payload
        message_body = {
            "post_call_data": post_call_data,
            "session_id": session_id,
            "run_id": run_id,
            "message_id": str(uuid.uuid4()),
            "enqueued_at": int(time.time() * 1000),  # Timestamp in milliseconds
        }

        # Prepare SQS message parameters
        message_params = {
            "QueueUrl": self.queue_url,
            "MessageBody": json.dumps(message_body),
            "DelaySeconds": min(max(delay_seconds, 0), 900),  # Clamp to SQS limits
        }

        # Add message attributes for filtering and monitoring
        message_params["MessageAttributes"] = {
            "session_id": {"DataType": "String", "StringValue": session_id},
            "run_id": {"DataType": "String", "StringValue": run_id},
            "message_type": {
                "DataType": "String",
                "StringValue": "post_call_submission",
            },
            "hco_account_id": {
                "DataType": "String",
                "StringValue": post_call_data.get("hco_account_id", "unknown"),
            },
            "hcp_account_id": {
                "DataType": "String",
                "StringValue": post_call_data.get("hcp_account_id", "unknown"),
            },
        }

        # Inject Sentry trace context for distributed tracing across SQS.
        message_params["MessageAttributes"] = inject_sentry_trace_into_sqs_attributes(
            message_params["MessageAttributes"]
        )

        # Add FIFO-specific parameters if needed
        if message_group_id:
            message_params["MessageGroupId"] = message_group_id
            # Use session_id + run_id as deduplication ID to prevent duplicates
            message_params["MessageDeduplicationId"] = f"{session_id}#{run_id}"

        try:
            logger.info(
                "Enqueueing post-call submission request",
                extra={
                    "session_id": session_id,
                    "run_id": run_id,
                    "queue_url": self.queue_url,
                    "delay_seconds": delay_seconds,
                    "hco_account_id": post_call_data.get("hco_account_id"),
                    "hcp_account_id": post_call_data.get("hcp_account_id"),
                },
            )

            # Send message to SQS
            response = self.sqs.send_message(**message_params)

            logger.info(
                "Post-call submission request enqueued successfully",
                extra={
                    "session_id": session_id,
                    "run_id": run_id,
                    "message_id": response.get("MessageId"),
                    "queue_url": self.queue_url,
                },
            )

            return response

        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "Unknown")
            logger.error(
                f"Failed to enqueue post-call submission request: {error_code}",
                extra={
                    "session_id": session_id,
                    "run_id": run_id,
                    "error": str(e),
                    "error_code": error_code,
                    "queue_url": self.queue_url,
                },
            )
            raise

        except Exception as e:
            logger.error(
                f"Unexpected error enqueueing post-call submission request: {e}",
                extra={
                    "session_id": session_id,
                    "run_id": run_id,
                    "error": str(e),
                },
            )
            raise


# Global instance for reuse
_post_call_enqueue_instance: Optional[PostCallEnqueue] = None


def get_post_call_enqueue() -> PostCallEnqueue:
    """
    Get shared PostCallEnqueue instance.

    Returns:
        Shared PostCallEnqueue instance
    """
    global _post_call_enqueue_instance

    if _post_call_enqueue_instance is None:
        _post_call_enqueue_instance = PostCallEnqueue()

    return _post_call_enqueue_instance


def enqueue_post_call_submission(
    post_call_data: Dict[str, Any],
    session_id: str,
    run_id: str,
    delay_seconds: int = 0,
) -> Dict[str, Any]:
    """
    Convenience function to enqueue post-call submission.

    Args:
        post_call_data: Post-call data to submit to Crm
        session_id: Session ID for tracking
        run_id: Run ID for tracking
        delay_seconds: Delay before message becomes available

    Returns:
        SQS response dictionary
    """
    enqueue_service = get_post_call_enqueue()
    return enqueue_service.enqueue_post_call_submission(
        post_call_data=post_call_data,
        session_id=session_id,
        run_id=run_id,
        delay_seconds=delay_seconds,
    )
