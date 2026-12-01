import asyncio
import json
import os
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import boto3
import sentry_sdk
from botocore.exceptions import BotoCoreError, ClientError

from libs.logging.logging import get_logger
from libs.sentry.trace_propagation import inject_sentry_trace_into_sqs_attributes

logger = get_logger(__name__)


def _queue_name_from_url(queue_url: str) -> str:
    """Extract the queue name (last path segment) from an SQS queue URL."""
    if not queue_url:
        return "unknown"
    return queue_url.rstrip("/").split("/")[-1]


class SQSClient:
    """AWS SQS client wrapper with lazy initialization and utility methods."""

    def __init__(self, region_name: Optional[str] = None):
        self.region_name = region_name or os.getenv("AWS_REGION", "us-west-2")
        self._client = None

    @property
    def client(self):
        """Get SQS client with lazy initialization."""
        if self._client is None:
            self._client = boto3.client("sqs", region_name=self.region_name)
        return self._client

    async def send_message(
        self,
        queue_url: str,
        message_body: Dict[str, Any] | str,
        message_attributes: Optional[Dict[str, Dict[str, str]]] = None,
        delay_seconds: int = 0,
    ) -> Dict[str, Any]:
        """
        Send a message to a standard SQS queue.

        Args:
            queue_url: SQS queue URL
            message_body: Message body (dict will be JSON encoded)
            message_attributes: Optional message attributes
            delay_seconds: Delay before message becomes available

        Returns:
            SQS response dict containing MessageId

        Raises:
            Exception: If message sending fails
        """
        try:
            # Add timestamp to message body for latency tracking
            if isinstance(message_body, dict):
                message_body = message_body.copy()  # Don't modify original
                message_body["sent_at"] = time.time()

            # Convert dict to JSON string if needed
            if isinstance(message_body, dict):
                body = json.dumps(message_body)
            else:
                body = message_body

            # Inject Sentry trace context so the consumer can link its trace
            # back to this producer (distributed tracing across SQS).
            message_attributes = inject_sentry_trace_into_sqs_attributes(
                message_attributes
            )

            # Prepare message parameters
            message_params = {
                "QueueUrl": queue_url,
                "MessageBody": body,
                "DelaySeconds": delay_seconds,
            }

            # Add message attributes if provided
            if message_attributes:
                message_params["MessageAttributes"] = message_attributes

            # Send message inside a queue.publish span for the Queues dashboard
            with sentry_sdk.start_span(
                op="queue.publish", name=_queue_name_from_url(queue_url)
            ) as span:
                span.set_data("messaging.system", "aws_sqs")
                span.set_data(
                    "messaging.destination.name", _queue_name_from_url(queue_url)
                )
                span.set_data("messaging.message.body.size", len(body.encode("utf-8")))

                response = self.client.send_message(**message_params)

                span.set_data("messaging.message.id", response.get("MessageId"))

            logger.debug(
                "Message sent to SQS successfully",
                extra={
                    "queue_url": queue_url,
                    "message_id": response.get("MessageId"),
                    "delay_seconds": delay_seconds,
                },
            )

            return response

        except (BotoCoreError, ClientError) as e:
            error_code = getattr(e, "response", {}).get("Error", {}).get("Code")

            # Capture AWS-specific context in Sentry
            sentry_sdk.set_context(
                "aws_sqs",
                {
                    "queue_url": queue_url,
                    "error_code": error_code,
                    "operation": "send_message",
                    "delay_seconds": delay_seconds,
                },
            )
            sentry_sdk.capture_exception(e)

            logger.error(
                f"AWS error sending message to SQS: {e}",
                extra={
                    "queue_url": queue_url,
                    "error_code": error_code,
                    "error_message": str(e),
                },
            )
            raise
        except Exception as e:
            # Capture general exception context in Sentry
            sentry_sdk.set_context(
                "aws_sqs",
                {
                    "queue_url": queue_url,
                    "operation": "send_message",
                    "delay_seconds": delay_seconds,
                },
            )
            sentry_sdk.capture_exception(e)

            logger.error(
                f"Failed to send message to SQS: {e}",
                extra={"queue_url": queue_url, "error": str(e)},
            )
            raise

    async def send_fifo_message(
        self,
        queue_url: str,
        message_body: Dict[str, Any] | str,
        message_group_id: str,
        message_deduplication_id: Optional[str] = None,
        message_attributes: Optional[Dict[str, Dict[str, str]]] = None,
        delay_seconds: int = 0,
    ) -> Dict[str, Any]:
        """
        Send a message to a FIFO SQS queue.

        Args:
            queue_url: SQS FIFO queue URL
            message_body: Message body (dict will be JSON encoded)
            message_group_id: Message group ID for FIFO ordering
            message_deduplication_id: Optional deduplication ID
            message_attributes: Optional message attributes
            delay_seconds: Delay before message becomes available

        Returns:
            SQS response dict containing MessageId

        Raises:
            Exception: If message sending fails
        """
        try:
            # Add timestamp to message body for latency tracking
            if isinstance(message_body, dict):
                message_body = message_body.copy()  # Don't modify original
                message_body["sent_at"] = time.time()

            # Convert dict to JSON string if needed
            if isinstance(message_body, dict):
                body = json.dumps(message_body)
            else:
                body = message_body

            # Inject Sentry trace context for distributed tracing across SQS.
            message_attributes = inject_sentry_trace_into_sqs_attributes(
                message_attributes
            )

            # Prepare FIFO message parameters
            message_params = {
                "QueueUrl": queue_url,
                "MessageBody": body,
                "MessageGroupId": message_group_id,
                "DelaySeconds": delay_seconds,
            }

            # Add deduplication ID if provided
            if message_deduplication_id:
                message_params["MessageDeduplicationId"] = message_deduplication_id

            # Add message attributes if provided
            if message_attributes:
                message_params["MessageAttributes"] = message_attributes

            # Send message inside a queue.publish span for the Queues dashboard
            with sentry_sdk.start_span(
                op="queue.publish", name=_queue_name_from_url(queue_url)
            ) as span:
                span.set_data("messaging.system", "aws_sqs")
                span.set_data(
                    "messaging.destination.name", _queue_name_from_url(queue_url)
                )
                span.set_data("messaging.message.body.size", len(body.encode("utf-8")))
                span.set_data("messaging.message.group.id", message_group_id)

                response = self.client.send_message(**message_params)

                span.set_data("messaging.message.id", response.get("MessageId"))

            logger.debug(
                "FIFO message sent to SQS successfully",
                extra={
                    "queue_url": queue_url,
                    "message_id": response.get("MessageId"),
                    "message_group_id": message_group_id,
                    "message_deduplication_id": message_deduplication_id,
                },
            )

            return response

        except (BotoCoreError, ClientError) as e:
            error_code = getattr(e, "response", {}).get("Error", {}).get("Code")

            # Capture AWS-specific context in Sentry
            sentry_sdk.set_context(
                "aws_sqs",
                {
                    "queue_url": queue_url,
                    "error_code": error_code,
                    "operation": "send_fifo_message",
                    "message_group_id": message_group_id,
                    "message_deduplication_id": message_deduplication_id,
                },
            )
            sentry_sdk.capture_exception(e)

            logger.error(
                f"AWS error sending FIFO message to SQS: {e}",
                extra={
                    "queue_url": queue_url,
                    "message_group_id": message_group_id,
                    "error_code": error_code,
                    "error_message": str(e),
                },
            )
            raise
        except Exception as e:
            # Capture general exception context in Sentry
            sentry_sdk.set_context(
                "aws_sqs",
                {
                    "queue_url": queue_url,
                    "operation": "send_fifo_message",
                    "message_group_id": message_group_id,
                    "message_deduplication_id": message_deduplication_id,
                },
            )
            sentry_sdk.capture_exception(e)

            logger.error(
                f"Failed to send FIFO message to SQS: {e}",
                extra={
                    "queue_url": queue_url,
                    "message_group_id": message_group_id,
                    "error": str(e),
                },
            )
            raise

    async def receive_messages(
        self,
        queue_url: str,
        max_number: int = 1,
        wait_time: int = 0,
        message_attribute_names: Optional[List[str]] = None,
        attribute_names: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Receive a batch of messages in a single request from an SQS queue.

        Args:
            queue_url: The SQS queue URL from which to receive messages
            max_number: The maximum number of messages to receive (1-10). The actual number
                       of messages received might be less.
            wait_time: The maximum time to wait (in seconds) before returning. When
                      this number is greater than zero, long polling is used. This
                      can result in reduced costs and fewer false empty responses.
            message_attribute_names: List of message attribute names to retrieve.
                                   Use ["All"] to retrieve all attributes.
            attribute_names: List of queue attribute names to retrieve.

        Returns:
            List of message dictionaries received. Each contains the body
            of the message and metadata and custom attributes.

        Raises:
            Exception: If receiving messages fails
        """
        try:
            # Prepare receive parameters
            receive_params = {
                "QueueUrl": queue_url,
                "MaxNumberOfMessages": min(max_number, 10),  # SQS limit is 10
                "WaitTimeSeconds": wait_time,
            }

            # Add message attribute names if provided
            if message_attribute_names:
                receive_params["MessageAttributeNames"] = message_attribute_names

            # Add attribute names if provided
            if attribute_names:
                receive_params["AttributeNames"] = attribute_names

            # Receive messages
            response = self.client.receive_message(**receive_params)
            messages = response.get("Messages", [])

            logger.debug(
                f"Received {len(messages)} messages from SQS",
                extra={
                    "queue_url": queue_url,
                    "max_number": max_number,
                    "wait_time": wait_time,
                    "messages_received": len(messages),
                },
            )

            for msg in messages:
                logger.info(
                    f"Received message: {msg.get('MessageId')}: {msg.get('Body')[:100]}..."
                )

            return messages

        except (BotoCoreError, ClientError) as e:
            error_code = getattr(e, "response", {}).get("Error", {}).get("Code")

            # Capture AWS-specific context in Sentry
            sentry_sdk.set_context(
                "aws_sqs",
                {
                    "queue_url": queue_url,
                    "error_code": error_code,
                    "operation": "receive_messages",
                    "max_number": max_number,
                    "wait_time": wait_time,
                },
            )
            sentry_sdk.capture_exception(e)

            logger.error(
                f"AWS error receiving messages from SQS: {e}",
                extra={
                    "queue_url": queue_url,
                    "error_code": error_code,
                    "error_message": str(e),
                },
            )
            raise
        except Exception as e:
            # Capture general exception context in Sentry
            sentry_sdk.set_context(
                "aws_sqs",
                {
                    "queue_url": queue_url,
                    "operation": "receive_messages",
                    "max_number": max_number,
                    "wait_time": wait_time,
                },
            )
            sentry_sdk.capture_exception(e)

            logger.error(
                f"Failed to receive messages from SQS: {e}",
                extra={"queue_url": queue_url, "error": str(e)},
            )
            raise

    async def send_message_batch(
        self, queue_url: str, entries: List[Dict[str, Any]], max_batch_size: int = 10
    ) -> Dict[str, Any]:
        """
        Send multiple messages to SQS queue in batches.

        Args:
            queue_url: SQS queue URL
            entries: List of message entries, each containing:
                - Id: Unique identifier for the message within the batch
                - MessageBody: Message body (string or dict)
                - MessageAttributes: Optional message attributes
                - DelaySeconds: Optional delay in seconds
            max_batch_size: Maximum number of messages per batch (max 10 for SQS)

        Returns:
            Combined response from all batch operations

        Raises:
            Exception: If batch sending fails
        """
        try:
            if not entries:
                return {"Successful": [], "Failed": []}

            all_successful = []
            all_failed = []

            # Process entries in batches of max_batch_size
            for i in range(0, len(entries), max_batch_size):
                batch = entries[i : i + max_batch_size]

                # Prepare batch entries
                prepared_entries = []
                for entry in batch:
                    prepared_entry = {
                        "Id": entry.get("Id", str(uuid.uuid4())),
                        "MessageBody": (
                            json.dumps(entry["MessageBody"])
                            if isinstance(entry["MessageBody"], dict)
                            else entry["MessageBody"]
                        ),
                    }

                    # Inject Sentry trace context into each message so each
                    # consumer can link back to this producer trace.
                    injected_attrs = inject_sentry_trace_into_sqs_attributes(
                        entry.get("MessageAttributes")
                    )
                    if injected_attrs:
                        prepared_entry["MessageAttributes"] = injected_attrs
                    if "DelaySeconds" in entry:
                        prepared_entry["DelaySeconds"] = entry["DelaySeconds"]

                    prepared_entries.append(prepared_entry)

                # Send batch inside a queue.publish span for the Queues dashboard
                with sentry_sdk.start_span(
                    op="queue.publish", name=_queue_name_from_url(queue_url)
                ) as span:
                    span.set_data("messaging.system", "aws_sqs")
                    span.set_data(
                        "messaging.destination.name", _queue_name_from_url(queue_url)
                    )
                    span.set_data(
                        "messaging.batch.message_count", len(prepared_entries)
                    )

                    response = self.client.send_message_batch(
                        QueueUrl=queue_url, Entries=prepared_entries
                    )

                # Collect results
                all_successful.extend(response.get("Successful", []))
                all_failed.extend(response.get("Failed", []))

                logger.debug(
                    f"Sent batch of {len(prepared_entries)} messages to SQS",
                    extra={
                        "queue_url": queue_url,
                        "batch_size": len(prepared_entries),
                        "successful_count": len(response.get("Successful", [])),
                        "failed_count": len(response.get("Failed", [])),
                    },
                )

            return {"Successful": all_successful, "Failed": all_failed}

        except (BotoCoreError, ClientError) as e:
            error_code = getattr(e, "response", {}).get("Error", {}).get("Code")

            # Capture AWS-specific context in Sentry
            sentry_sdk.set_context(
                "aws_sqs",
                {
                    "queue_url": queue_url,
                    "error_code": error_code,
                    "operation": "send_message_batch",
                    "batch_size": len(entries),
                    "max_batch_size": max_batch_size,
                },
            )
            sentry_sdk.capture_exception(e)

            logger.error(
                f"AWS error sending batch messages to SQS: {e}",
                extra={
                    "queue_url": queue_url,
                    "batch_size": len(entries),
                    "error_code": error_code,
                    "error_message": str(e),
                },
            )
            raise
        except Exception as e:
            # Capture general exception context in Sentry
            sentry_sdk.set_context(
                "aws_sqs",
                {
                    "queue_url": queue_url,
                    "operation": "send_message_batch",
                    "batch_size": len(entries),
                    "max_batch_size": max_batch_size,
                },
            )
            sentry_sdk.capture_exception(e)

            logger.error(
                f"Failed to send batch messages to SQS: {e}",
                extra={
                    "queue_url": queue_url,
                    "batch_size": len(entries),
                    "error": str(e),
                },
            )
            raise


class SQSBatcher:
    """
    SQS message batcher that collects messages and sends them in batches.
    Useful for reducing API calls and improving throughput.
    """

    def __init__(
        self, queue_url: str, max_batch_size: int = 10, max_wait_time: float = 10.0
    ):
        """
        Initialize SQS batcher.

        Args:
            queue_url: SQS queue URL
            max_batch_size: Maximum messages per batch (max 10 for SQS)
            max_wait_time: Maximum time to wait before sending batch (seconds)
        """
        self.queue_url = queue_url
        self.max_batch_size = min(max_batch_size, 10)  # SQS limit is 10
        self.max_wait_time = max_wait_time
        self.max_batch_size_bytes = 1048576  # 1MB SQS batch limit
        self.sqs_client = get_sqs_client()

        self._batch_buffer = []
        self._batch_size_bytes = 0
        self._batch_lock = asyncio.Lock()
        self._batch_task = None
        self._last_batch_time = None

    def _calculate_message_size(self, entry: Dict[str, Any]) -> int:
        """Calculate the size of a message entry in bytes."""
        # Convert message body to JSON if it's a dict
        if isinstance(entry["MessageBody"], dict):
            body = json.dumps(entry["MessageBody"])
        else:
            body = entry["MessageBody"]

        size = len(body.encode("utf-8"))

        # Add size of message attributes
        if "MessageAttributes" in entry:
            for key, attr in entry["MessageAttributes"].items():
                size += len(key.encode("utf-8"))
                size += len(attr.get("StringValue", "").encode("utf-8"))
                size += len(attr.get("DataType", "").encode("utf-8"))

        # Add overhead for SQS message structure
        size += 100  # Conservative estimate for SQS overhead

        return size

    async def add_message(
        self,
        message_body: Dict[str, Any] | str,
        message_attributes: Optional[Dict[str, Dict[str, str]]] = None,
        delay_seconds: int = 0,
    ) -> None:
        """
        Add a message to the batch buffer.

        Args:
            message_body: Message body (dict will be JSON encoded)
            message_attributes: Optional message attributes
            delay_seconds: Delay before message becomes available
        """
        async with self._batch_lock:
            # Create batch entry
            entry = {"Id": str(uuid.uuid4()), "MessageBody": message_body}

            if message_attributes:
                entry["MessageAttributes"] = message_attributes
            if delay_seconds > 0:
                entry["DelaySeconds"] = delay_seconds

            # Calculate message size
            message_size = self._calculate_message_size(entry)

            # Check if adding this message would exceed batch size limit
            if (
                self._batch_size_bytes + message_size > self.max_batch_size_bytes
                and self._batch_buffer
            ):
                # Send current batch first
                await self._send_batch()

            # Check if single message exceeds limit (shouldn't happen in normal cases)
            if message_size > self.max_batch_size_bytes:
                logger.warning(
                    f"Message size {message_size} bytes exceeds batch limit, sending individually"
                )
                # Send this message individually using regular SQS client
                await self.sqs_client.send_message(
                    queue_url=self.queue_url,
                    message_body=message_body,
                    message_attributes=message_attributes,
                    delay_seconds=delay_seconds,
                )
                return

            self._batch_buffer.append(entry)
            self._batch_size_bytes += message_size

            # Start batch timer if this is the first message
            if len(self._batch_buffer) == 1:
                self._last_batch_time = datetime.now()
                if self._batch_task is None or self._batch_task.done():
                    self._batch_task = asyncio.create_task(self._batch_timer())

            # Send immediately if batch is full (by count or size)
            if (
                len(self._batch_buffer) >= self.max_batch_size
                or self._batch_size_bytes >= self.max_batch_size_bytes * 0.9
            ):  # 90% of limit
                await self._send_batch()

    async def _batch_timer(self):
        """Timer that sends batch after max_wait_time."""
        try:
            await asyncio.sleep(self.max_wait_time)
            async with self._batch_lock:
                if self._batch_buffer:
                    await self._send_batch()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            # Capture batch timer error in Sentry
            sentry_sdk.set_context(
                "aws_sqs_batcher",
                {
                    "queue_url": self.queue_url,
                    "operation": "batch_timer",
                    "batch_buffer_size": len(self._batch_buffer),
                },
            )
            sentry_sdk.capture_exception(e)
            logger.error(f"Error in batch timer: {e}")

    async def _send_batch(self):
        """Send current batch of messages."""
        if not self._batch_buffer:
            return

        try:
            batch_to_send = self._batch_buffer.copy()
            batch_size_bytes = self._batch_size_bytes
            self._batch_buffer.clear()
            self._batch_size_bytes = 0

            # Cancel timer task if running
            if self._batch_task and not self._batch_task.done():
                self._batch_task.cancel()

            # Send batch
            response = await self.sqs_client.send_message_batch(
                queue_url=self.queue_url, entries=batch_to_send
            )

            # Log results
            successful_count = len(response.get("Successful", []))
            failed_count = len(response.get("Failed", []))

            logger.debug(
                "Batch sent to SQS",
                extra={
                    "queue_url": self.queue_url,
                    "batch_size": len(batch_to_send),
                    "batch_size_bytes": batch_size_bytes,
                    "successful_count": successful_count,
                    "failed_count": failed_count,
                },
            )

            # Log failures
            for failed in response.get("Failed", []):
                logger.error(
                    "Failed to send message in batch",
                    extra={
                        "message_id": failed.get("Id"),
                        "error_code": failed.get("Code"),
                        "error_message": failed.get("Message"),
                        "sender_fault": failed.get("SenderFault", False),
                    },
                )

        except Exception as e:
            # Capture batch send error in Sentry
            sentry_sdk.set_context(
                "aws_sqs_batcher",
                {
                    "queue_url": self.queue_url,
                    "operation": "_send_batch",
                    "batch_size": len(self._batch_buffer),
                    "batch_size_bytes": self._batch_size_bytes,
                },
            )
            sentry_sdk.capture_exception(e)

            logger.error(
                f"Failed to send batch: {e}",
                extra={
                    "queue_url": self.queue_url,
                    "batch_size": len(self._batch_buffer),
                    "batch_size_bytes": self._batch_size_bytes,
                },
            )
            # Re-add messages to buffer for retry logic (optional)
            # self._batch_buffer.extend(batch_to_send)
            raise

    async def flush(self):
        """Force send any remaining messages in the buffer."""
        async with self._batch_lock:
            if self._batch_buffer:
                await self._send_batch()

    async def close(self):
        """Close the batcher and send any remaining messages."""
        await self.flush()
        if self._batch_task and not self._batch_task.done():
            self._batch_task.cancel()


# Global SQS client instance
_sqs_client = None


def get_sqs_client() -> SQSClient:
    """Get global SQS client instance with lazy initialization."""
    global _sqs_client
    if _sqs_client is None:
        _sqs_client = SQSClient()
    return _sqs_client


WORKFLOW_EXECUTION_QUEUE_URL = os.getenv("AWS_SQS_WORKFLOW_EXECUTION_QUEUE_URL")


async def publish_workflow_job(
    session_id: str,
    run_id: str,
    message: str,
    user_id: str,
    user_email: str,
    tenant_id: str,
    provider_user_id: Optional[str] = None,
    session_type: Optional[str] = None,
    user_role: Optional[str] = None,
    user_persona: Optional[str] = None,
    thread_id: Optional[str] = None,
    tam_user_id: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Enqueue a workflow execution job to SQS."""
    if not WORKFLOW_EXECUTION_QUEUE_URL:
        raise RuntimeError(
            "AWS_SQS_WORKFLOW_EXECUTION_QUEUE_URL is not configured. "
            "Set this environment variable to enable queue-based workflow execution."
        )

    payload: Dict[str, Any] = {
        "session_id": session_id,
        "run_id": run_id,
        "message": message,
        "user_id": user_id,
        "user_email": user_email,
        "tenant_id": tenant_id,
        "provider_user_id": provider_user_id,
        "session_type": session_type,
        "user_role": user_role,
        "user_persona": user_persona,
        "thread_id": thread_id,
        "tam_user_id": tam_user_id,
        "options": options,
        "enqueued_at": time.time(),
    }

    attrs = create_message_attributes(
        event_type="workflow_execution",
        session_id=session_id,
        run_id=run_id,
    )
    return await get_sqs_client().send_message(
        queue_url=WORKFLOW_EXECUTION_QUEUE_URL,
        message_body=payload,
        message_attributes=attrs,
    )


def create_message_attributes(**kwargs) -> Dict[str, Dict[str, str]]:
    """
    Create SQS message attributes from keyword arguments.

    Args:
        **kwargs: Key-value pairs to convert to message attributes

    Returns:
        Dict formatted for SQS MessageAttributes

    Example:
        attrs = create_message_attributes(
            webhook_type='vapi',
            org_id='123',
            received_at=datetime.now().isoformat()
        )
    """
    attributes = {}

    for key, value in kwargs.items():
        # Convert value to string and determine data type
        if isinstance(value, str):
            attributes[key] = {"StringValue": value, "DataType": "String"}
        elif isinstance(value, (int, float)):
            attributes[key] = {"StringValue": str(value), "DataType": "Number"}
        elif isinstance(value, datetime):
            attributes[key] = {"StringValue": value.isoformat(), "DataType": "String"}
        else:
            # Convert other types to string
            attributes[key] = {"StringValue": str(value), "DataType": "String"}

    return attributes
