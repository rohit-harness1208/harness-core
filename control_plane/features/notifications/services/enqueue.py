"""Send a notification to the notification queue.

Copied from ``libs/queue/notification_enqueue.py``. Changes: the queue URL
comes from Settings (``events.notification_queue_url``, read raw: a blank or
``not-provided`` value is used as-is, as before).
"""

import json
from typing import List, Optional

import boto3
import sentry_sdk
from botocore.exceptions import ClientError

from control_plane.config import get_settings
from control_plane.events.sentry import inject_sentry_trace_into_sqs_attributes
from control_plane.features.notifications.domain.data_models import (
    NotificationConfig,
    NotificationMethod,
)


def _queue_name_from_url(queue_url: str) -> str:
    """Extract the queue name (last path segment) from an SQS queue URL."""
    if not queue_url:
        return "unknown"
    return queue_url.rstrip("/").split("/")[-1]


class NotificationEnqueue:
    def __init__(self):
        self.sqs = boto3.client(
            "sqs",
        )
        self._configured_queue_url = get_settings().events.notification_queue_url
        if not self._configured_queue_url:
            # Fallback to queue name resolution for backward compatibility
            self.queue_name = "notification-queue-queue"
            self._resolved_queue_url = None
        else:
            self._resolved_queue_url = self._configured_queue_url

    @property
    def queue_url(self) -> str:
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

    def enqueue(
        self,
        config: NotificationConfig,
        methods: List[NotificationMethod],
        delay_seconds: int = 0,
        notification_id: Optional[str] = None,
    ) -> dict:
        """
        Enqueue notification message to SQS.

        Args:
            config: Notification configuration
            methods: List of notification methods to use
            delay_seconds: Delay before message becomes available
            notification_id: Database notification record ID

        Returns:
            SQS send message response
        """
        message = {
            "config": config.model_dump(exclude_none=True),
            "methods": [method.value for method in methods],
            "notification_id": notification_id,  # Add notification ID to message
        }

        message_attributes = inject_sentry_trace_into_sqs_attributes(
            {
                "user_id": {
                    "StringValue": str(config.user_id),
                    "DataType": "String",
                },
                "event_id": {
                    "StringValue": config.event_id.value if config.event_id else "",
                    "DataType": "String",
                },
            }
        )
        body = json.dumps(message, default=str)

        try:
            # Match libs.aws.sqs.SQSClient: publish under a queue.publish span so
            # the Queues dashboard links this producer hop into the active trace
            # (e.g. trigger-processor → notification-queue → notification-processor).
            with sentry_sdk.start_span(
                op="queue.publish", name=_queue_name_from_url(self.queue_url)
            ) as span:
                span.set_data("messaging.system", "aws_sqs")
                span.set_data(
                    "messaging.destination.name", _queue_name_from_url(self.queue_url)
                )
                span.set_data("messaging.message.body.size", len(body.encode("utf-8")))

                response = self.sqs.send_message(
                    QueueUrl=self.queue_url,
                    MessageBody=body,
                    DelaySeconds=delay_seconds,
                    MessageAttributes=message_attributes,
                )
                span.set_data("messaging.message.id", response.get("MessageId"))
            return response
        except ClientError as e:
            raise RuntimeError(f"Failed to enqueue notification: {e}")


class SQSService:
    """Legacy interface for compatibility"""

    def __init__(self):
        self.enqueue_service = NotificationEnqueue()

    def send(self, queue_name: str, message_data: dict) -> dict:
        """
        Legacy send method for backward compatibility.

        Args:
            queue_name: Name of the SQS queue (ignored, uses configured queue)
            message_data: Message data with structure:
                {
                    'id': str,
                    'body': dict,
                    'groupId': str,
                    'deduplicationId': str,
                    'delaySeconds': int
                }
        """
        # Support both legacy queue name and new notification queue
        supported_queues = ["notification-queue-queue", "notification"]
        if queue_name not in supported_queues:
            raise ValueError(
                f"Unsupported queue: {queue_name}. Supported: {supported_queues}"
            )

        body = message_data["body"]
        config_data = body.get("config", {})
        methods_data = body.get("methods", [])

        # Convert to proper objects
        config = NotificationConfig(**config_data)
        methods = [NotificationMethod(method) for method in methods_data]

        # Override deduplication ID if provided
        if "deduplicationId" in message_data:
            config.deduplication_id = message_data["deduplicationId"]

        return self.enqueue_service.enqueue(
            config=config,
            methods=methods,
            delay_seconds=message_data.get("delaySeconds", 0),
        )
