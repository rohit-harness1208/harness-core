"""Copied from ``notification/services/notification_service.py``; unchanged apart from imports."""

import json
from typing import Optional

from botocore.exceptions import ClientError
from libs.data_models.notification.notification_models import (
    NotificationListRequest,
    NotificationListResponse,
    NotificationRequest,
    NotificationResponse,
)
from libs.logging.logging import get_logger

from control_plane.events.sentry import inject_sentry_trace_into_sqs_attributes
from control_plane.features.notifications.domain.data_models import (
    MessageMap,
)
from control_plane.features.notifications.services.enqueue import NotificationEnqueue
from control_plane.features.notifications.services.table import NotificationTableService

logger = get_logger(__name__)


class NotificationService:
    """Service for handling notification API operations"""

    def __init__(self):
        self.notification_enqueue = NotificationEnqueue()
        self.notification_table_service = NotificationTableService()

    async def send_notification(
        self, request: NotificationRequest, sent_by: Optional[str] = None
    ) -> NotificationResponse:
        """
        Send a notification by enqueuing it to SQS with simplified structure.

        Args:
            request: NotificationRequest containing notification details
            sent_by: Optional user ID who triggered the notification

        Returns:
            NotificationResponse with success status and details
        """
        try:
            # Determine event_id (default to CUSTOM_NOTIFICATION if not provided)
            event_id = request.event_id or MessageMap.CUSTOM_NOTIFICATION

            # Create notification record in database first
            notification_record = (
                self.notification_table_service.create_notification_record(
                    user_id=request.user_id,
                    channels=request.channels,
                    content={
                        "title": request.title,
                        "message": request.message,
                        "variables": request.variables,
                    },
                    event_id=request.event_id.value,
                    sent_by=sent_by,
                    save=True,
                )
            )

            # Create simplified payload for queue
            queue_payload = {
                "user_id": request.user_id,
                "channels": [channel.value for channel in request.channels],
                "variables": request.variables,
                "title": request.title,
                "message": request.message,
                "event_id": request.event_id.value,
                "notification_id": notification_record.notification_id,
            }

            # Enqueue directly to SQS with simplified payload
            result = self.notification_enqueue.sqs.send_message(
                QueueUrl=self.notification_enqueue.queue_url,
                MessageBody=json.dumps(queue_payload),  # Convert to JSON string
                MessageAttributes=inject_sentry_trace_into_sqs_attributes(
                    {
                        "user_id": {
                            "StringValue": request.user_id,
                            "DataType": "String",
                        },
                        "event_id": {
                            "StringValue": request.event_id.value,
                            "DataType": "String",
                        },
                    }
                ),
            )

            logger.info(
                f"Notification {notification_record.notification_id} enqueued for user {request.user_id}, event {request.event_id.value}, message_id {result.get('MessageId')}"
            )

            return NotificationResponse(
                success=True,
                message_id=result.get("MessageId"),
                queue_url=self.notification_enqueue.queue_url,
                user_id=request.user_id,
                event_id=request.event_id.value,
                notification_id=notification_record.notification_id,
            )

        except ClientError as e:
            error_msg = f"AWS error enqueueing notification: {str(e)}"
            logger.error(error_msg)
            return NotificationResponse(
                success=False,
                user_id=request.user_id,
                event_id=event_id.value,
                error=error_msg,
            )
        except Exception as e:
            error_msg = f"Error enqueueing notification: {str(e)}"
            logger.error(error_msg)
            return NotificationResponse(
                success=False,
                user_id=request.user_id,
                event_id=event_id.value,
                error=error_msg,
            )

    async def get_user_notifications(
        self, user_id: str, request: NotificationListRequest
    ) -> NotificationListResponse:
        """
        Get paginated notifications for a user with filtering.

        Args:
            user_id: User ID to get notifications for
            request: NotificationListRequest containing pagination and filter parameters

        Returns:
            NotificationListResponse with notifications and pagination info
        """
        try:
            from datetime import datetime

            from libs.data_models.notification.notification_table_models import (
                NotificationStatus,
            )

            # Parse date filters if provided
            start_date_parsed = None
            end_date_parsed = None

            if request.start_date:
                try:
                    start_date_parsed = int(
                        datetime.fromisoformat(
                            request.start_date.replace("Z", "+00:00")
                        ).timestamp()
                    )
                except ValueError:
                    logger.warning(f"Invalid start_date format: {request.start_date}")

            if request.end_date:
                try:
                    end_date_parsed = int(
                        datetime.fromisoformat(
                            request.end_date.replace("Z", "+00:00")
                        ).timestamp()
                    )
                except ValueError:
                    logger.warning(f"Invalid end_date format: {request.end_date}")

            # Parse status filter
            status_filter = None
            if request.status:
                try:
                    status_filter = NotificationStatus(request.status.lower())
                except ValueError:
                    logger.warning(f"Invalid status filter: {request.status}")

            # Default to SENT status if no status filter is provided
            # This ensures we only show successfully delivered notifications by default
            if status_filter is None:
                status_filter = NotificationStatus.SENT

            # Get paginated notifications from table service
            result = self.notification_table_service.get_user_notifications_paginated(
                user_id=user_id,
                page=request.page,
                page_size=request.page_size,
                status=status_filter,
                start_date=start_date_parsed,
                end_date=end_date_parsed,
                unread_only=request.unread_only,
            )

            # Get total unread count for user
            total_unread = self.notification_table_service.get_unread_count(user_id)

            # Convert notification records to dict format
            notifications_data = []
            for notification in result.get("notifications", []):
                # Handle status - could be string or enum
                status_value = notification.status
                if hasattr(status_value, "value"):
                    status_value = status_value.value

                # Handle channels - could be strings or enums
                channels_values = []
                for channel in notification.channels:
                    if hasattr(channel, "value"):
                        channels_values.append(channel.value)
                    else:
                        channels_values.append(str(channel))

                # Get navigation from rendered_content (already rendered by inapp_handler)
                navigation = None
                if notification.rendered_content:
                    # Check in_app rendered content first
                    inapp_rendered = notification.rendered_content.get("in_app", {})
                    navigation = inapp_rendered.get("navigation")
                    # Fallback: check top-level navigation in rendered_content
                    if not navigation:
                        navigation = notification.rendered_content.get("navigation")

                notification_dict = {
                    "notification_id": notification.notification_id,
                    "user_id": notification.user_id,
                    "sent_by": notification.sent_by,
                    "status": status_value,
                    "channels": channels_values,
                    "is_read": notification.is_read,
                    "content": notification.content,
                    "rendered_content": notification.rendered_content,
                    "event_id": notification.event_id,
                    "created_at": notification.created_at,
                    "updated_at": notification.updated_at,
                    "last_status_updated_at": notification.last_status_updated_at,
                    "navigation": navigation,
                }
                notifications_data.append(notification_dict)

            # Build pagination info following the session search pattern
            total_results = result.get("total_count", 0)
            total_pages = result.get("total_pages", 1)
            has_next = result.get("has_next", False)
            has_prev = result.get("has_prev", False)

            pagination_info = {
                "current_page": request.page,
                "page_size": request.page_size,
                "total_results": total_results,
                "total_pages": total_pages,
                "total_unread": total_unread,
                "has_next_page": has_next,
                "has_previous_page": has_prev,
                "next_page": request.page + 1 if has_next else None,
                "previous_page": request.page - 1 if has_prev else None,
            }

            # Build filters applied info
            filters_applied = {
                "has_status_filter": bool(request.status),
                "has_channel_filter": bool(request.channel),
                "has_date_filter": bool(request.start_date or request.end_date),
                "unread_only": request.unread_only,
            }

            return NotificationListResponse(
                notifications=notifications_data,
                pagination=pagination_info,
                filters_applied=filters_applied,
            )

        except Exception as e:
            error_msg = f"Error retrieving user notifications: {str(e)}"
            logger.error(error_msg)
            # Return empty result on error
            return NotificationListResponse(
                notifications=[],
                pagination={
                    "current_page": request.page,
                    "page_size": request.page_size,
                    "total_results": 0,
                    "total_pages": 0,
                    "total_unread": 0,
                    "has_next_page": False,
                    "has_previous_page": False,
                    "next_page": None,
                    "previous_page": None,
                },
                filters_applied={
                    "has_status_filter": bool(request.status),
                    "has_channel_filter": bool(request.channel),
                    "has_date_filter": bool(request.start_date or request.end_date),
                    "unread_only": request.unread_only,
                },
            )

    async def mark_all_notifications_as_read(self, user_id: str) -> dict:
        """
        Mark all notifications as read for a user.

        Args:
            user_id: User ID to mark all notifications as read for

        Returns:
            Dict containing success status and count of marked notifications
        """
        try:
            result = self.notification_table_service.mark_all_as_read(user_id)
            logger.info(
                f"Marked {result.get('marked_count', 0)} notifications as read for user {user_id}"
            )
            return result
        except Exception as e:
            logger.error(
                f"Error marking all notifications as read for user {user_id}: {e}"
            )
            return {"marked_count": 0, "success": False, "error": str(e)}
