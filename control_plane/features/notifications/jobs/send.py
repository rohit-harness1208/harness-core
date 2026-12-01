"""Deliver one queued notification (the notification queue's messages).

Copied from ``processors/notification_processors/notification_processor.py``.
The polling loop, delete and per-message Sentry transaction now come from the
worker's queue reader (``control_plane.events.QueueConsumer``, itself a copy
of this loop); this is the queue's handler for its (non-event) messages.

Changes: ``SendNotification`` replaces ``NotificationProcessor``'s loop with
``__call__`` (the received-message log line, then ``handle_message_async``
with the reader's transaction). ``handle_message_async`` and
``_create_notification_record_if_needed`` are unchanged: a failure is captured,
the record marked failed, and the error re-raised so the message is retried.
"""

import time
from typing import Optional

import sentry_sdk
from libs.data_models.notification.notification_table_models import (
    NotificationStatus,
)
from libs.logging.logging import get_logger
from libs.sentry import add_breadcrumb, capture_exception

from control_plane.features.notifications.domain.data_models import (
    NotificationConfig,
    NotificationMethod,
)
from control_plane.features.notifications.services.delivery.endpoints import (
    UserEndpointService,
)
from control_plane.features.notifications.services.delivery.message_parser import (
    MessageParser,
)
from control_plane.features.notifications.services.delivery.sender import (
    NotificationSender,
)
from control_plane.features.notifications.services.table import (
    NotificationTableService,
)

logger = get_logger(__name__)


class SendNotification:
    """Handler for messages on the notification queue."""

    def __init__(self):
        self.notification_table_service = NotificationTableService()
        self.message_parser = MessageParser()
        self.notification_sender = NotificationSender()
        self.user_endpoint_service = UserEndpointService()

    async def __call__(self, message: dict) -> None:
        # DEBUG: capture SQS redelivery signal for the notification queue.
        logger.info(
            "notification message received: message_id=%s, approximate_receive_count=%s",
            message.get("MessageId"),
            message.get("Attributes", {}).get("ApproximateReceiveCount"),
        )
        await self.handle_message_async(
            message, txn=sentry_sdk.get_current_scope().transaction
        )

    async def handle_message_async(self, message, txn=None):
        """Handle incoming notification message from SQS asynchronously."""
        try:
            # Parse message using MessageParser
            config, methods, notification_id = self.message_parser.parse_message(
                message
            )

            event_id_value = (
                config.event_id.value
                if hasattr(config.event_id, "value")
                else str(config.event_id)
                if config.event_id
                else None
            )
            # Tag the per-message transaction only — never sentry_sdk.set_tag,
            # which binds the isolation scope and leaks across this SQS loop.
            if txn is not None:
                if event_id_value:
                    txn.set_tag("event_id", event_id_value)
                if isinstance(config.user_id, str):
                    txn.set_tag("user_id", config.user_id)

            # Determine user count for logging
            user_count = (
                1
                if isinstance(config.user_id, str)
                else len(config.user_id)
                if config.user_id
                else 0
            )
            logger.debug(
                f"Processing notification for {user_count} user(s), event {config.event_id}, methods {methods}"
            )

            # Add breadcrumb for tracking
            add_breadcrumb(
                message=f"Processing notification for {user_count} user(s)",
                category="notification",
                level="info",
                data={
                    "user_count": user_count,
                    "user_id_type": (
                        "single" if isinstance(config.user_id, str) else "bulk"
                    ),
                    "event_id": event_id_value,
                    "methods": [method.value for method in methods],
                },
            )

            # Create notification record if no ID provided
            notification_id = await self._create_notification_record_if_needed(
                config, methods, notification_id
            )

            # Normalize user_id to list for bulk processing
            user_ids = (
                [config.user_id] if isinstance(config.user_id, str) else config.user_id
            )

            if not user_ids:
                logger.warning("No user IDs provided, skipping notification")
                return

            logger.debug(f"Processing notification for {len(user_ids)} user(s)")

            # Process each user individually
            overall_results = []
            successful_users = 0

            for user_id in user_ids:
                try:
                    # Create individual notification record for this user with ALL channels
                    user_notification_id = None
                    try:
                        # Map methods to channels for this user
                        channels = self.message_parser.map_methods_to_channels(methods)

                        # Create notification record for this user
                        user_notification_record = (
                            self.notification_table_service.create_notification_record(
                                user_id=user_id,
                                channels=channels,  # All channels (PUSH, IN_APP)
                                content={
                                    "title": config.title or "",
                                    "message": config.message or "",
                                    "variables": (
                                        config.variables.model_dump(exclude_none=True)
                                        if config.variables
                                        else {}
                                    ),
                                    "tokens": config.tokens or [],
                                    "references": config.references or {},
                                },
                                event_id=(
                                    config.event_id.value
                                    if hasattr(config.event_id, "value")
                                    else str(config.event_id)
                                    if config.event_id
                                    else ""
                                ),
                                sent_by=None,
                                save=True,
                            )
                        )
                        user_notification_id = user_notification_record.notification_id
                        logger.debug(
                            f"Created notification record {user_notification_id} for user {user_id}"
                        )
                    except Exception as create_error:
                        logger.error(
                            f"Failed to create notification record for user {user_id}: {create_error}"
                        )
                        # Continue without notification_id for backwards compatibility

                    # Create individual config for this user
                    individual_config = NotificationConfig(
                        user_id=user_id,
                        tenant_id=config.tenant_id,
                        event_id=config.event_id,
                        tokens=config.tokens,
                        title=config.title,
                        message=config.message,
                        variables=config.variables,
                        references=config.references,
                        media_type=config.media_type,
                        is_template=config.is_template,
                        allow_duplicates=config.allow_duplicates,
                        deduplication_id=config.deduplication_id,
                        save=config.save,
                    )

                    # For push notifications, get this user's SNS endpoints
                    if any(method == NotificationMethod.PUSH for method in methods):
                        individual_config.tokens = (
                            await self.user_endpoint_service.get_user_push_endpoints(
                                user_id
                            )
                        )

                    # Process this individual user with their notification_id
                    result = await self.notification_sender.send_notification(
                        individual_config,
                        methods,
                        user_notification_id,  # Pass the user-specific notification_id
                    )

                    overall_results.append({"user_id": user_id, "result": result})

                    if result.get("successful_methods", 0) > 0:
                        successful_users += 1

                    # Update notification status based on delivery results
                    if user_notification_id:
                        try:
                            overall_success = result.get("successful_methods", 0) > 0
                            status = (
                                NotificationStatus.SENT
                                if overall_success
                                else NotificationStatus.FAILED
                            )

                            error_message = None
                            if not overall_success:
                                failed_methods = []
                                for method_name, method_result in result.get(
                                    "results", {}
                                ).items():
                                    if not method_result.get("success", False):
                                        failed_methods.append(
                                            f"{method_name}: {method_result.get('error', 'Unknown error')}"
                                        )
                                error_message = (
                                    f"Failed methods: {'; '.join(failed_methods)}"
                                )

                            # Get resolved title and message from handlers
                            resolved_title = None
                            resolved_message = None

                            # Extract resolved content from successful handlers
                            for method_name, method_result in result.get(
                                "results", {}
                            ).items():
                                if method_result.get("success") and method_result.get(
                                    "rendered_content"
                                ):
                                    handler_content = method_result["rendered_content"]
                                    if "title" in handler_content:
                                        resolved_title = handler_content["title"]
                                    # Handle both 'message' (in-app) and 'body' (push) keys
                                    if "message" in handler_content:
                                        resolved_message = handler_content["message"]
                                    elif "body" in handler_content:
                                        resolved_message = handler_content["body"]
                                    # Use the first successful handler's resolved content
                                    break

                            # Update the notification status AND original content with resolved values
                            self.notification_table_service.update_notification_status(
                                notification_id=user_notification_id,
                                status=status,
                                error_message=error_message,
                                delivery_attempt={
                                    "timestamp": int(time.time()),
                                    "user_results": result,
                                    "successful_methods": result.get(
                                        "successful_methods", 0
                                    ),
                                    "total_methods": result.get("total_methods", 0),
                                },
                                rendered_content=result.get("rendered_content", {}),
                                resolved_title=resolved_title,
                                resolved_message=resolved_message,
                            )
                            logger.debug(
                                f"Updated notification {user_notification_id} status to {status.value}"
                            )
                        except Exception as update_error:
                            logger.error(
                                f"Failed to update notification status for {user_notification_id}: {update_error}"
                            )

                    logger.debug(f"Notification processed for user {user_id}: {result}")

                except Exception as user_error:
                    logger.error(
                        f"Error processing notification for user {user_id}: {user_error}"
                    )
                    overall_results.append(
                        {
                            "user_id": user_id,
                            "result": {"success": False, "error": str(user_error)},
                        }
                    )

            # Log overall bulk processing results
            logger.debug(
                f"Bulk notification completed: {successful_users}/{len(user_ids)} users successful"
            )

            # Update original notification record status if provided
            if notification_id:
                overall_success = successful_users > 0
                self.notification_table_service.update_notification_status(
                    notification_id=notification_id,
                    status=(
                        NotificationStatus.SENT
                        if overall_success
                        else NotificationStatus.FAILED
                    ),
                    error_message=(
                        None
                        if overall_success
                        else f"Failed for {len(user_ids) - successful_users}/{len(user_ids)} users"
                    ),
                    delivery_attempt={
                        "timestamp": int(time.time()),
                        "bulk_results": overall_results,
                        "total_users": len(user_ids),
                        "successful_users": successful_users,
                        "failed_users": len(user_ids) - successful_users,
                    },
                )
            else:
                logger.info(
                    "No notification ID available - bulk notification processed but not tracked in database"
                )

        except Exception as e:
            logger.error(f"Error processing notification message: {e}")

            # Try to extract or create notification ID and update status to failed
            try:
                # Parse the message to get notification details for error tracking
                config, methods, notification_id = self.message_parser.parse_message(
                    message
                )

                # Create notification record for error tracking if needed
                if not notification_id:
                    notification_id = await self._create_notification_record_if_needed(
                        config, methods, None
                    )

                if notification_id:
                    self.notification_table_service.update_notification_status(
                        notification_id=notification_id,
                        status=NotificationStatus.FAILED,
                        error_message=str(e),
                        delivery_attempt={
                            "timestamp": int(time.time()),
                            "error": str(e),
                            "stage": "processing",
                        },
                    )
            except Exception as update_error:
                logger.error(
                    f"Failed to update notification status after error: {update_error}"
                )

            # Capture exception in Sentry
            capture_exception(
                e,
                tags={
                    "component": "notification_processor",
                    "error_type": "message_processing",
                },
                extra={
                    "message_body": message.get("Body", "")[:1000],  # First 1000 chars
                    "message_id": message.get("MessageId"),
                },
            )
            raise

    async def _create_notification_record_if_needed(
        self, config: NotificationConfig, methods, notification_id: str
    ) -> Optional[str]:
        """Create notification record if no ID provided and it's a single user notification."""
        if notification_id:
            return notification_id

        # Don't create any records here - they will be created in the per-user loop
        # This prevents duplicate record creation for both single and bulk users
        if isinstance(config.user_id, str):
            logger.debug(
                "Single user notification - individual record will be created in processing loop"
            )
            return None
        elif isinstance(config.user_id, list):
            logger.debug(
                f"Bulk notification with {len(config.user_id)} users - individual records will be created per user"
            )
            return None

        return None
