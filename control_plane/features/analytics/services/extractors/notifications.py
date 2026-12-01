#!/usr/bin/env python3
"""
Notifications Analytics Extractor

Extracts and processes notification data for analytics using efficient GSI queries.
Flattens nested objects (content, rendered_content, navigation) for CSV export.

Copied from ``processors/analytics_processors/notifications_analytics_extractor.py``. Changes: reads go through ``Notifications`` (same queries, one transaction each); the table name is Settings ``analytics.notification_table_name`` (raw, the old default when unset).
"""

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

from libs.data_models.notification.notification_table_models import NotificationRecord
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.features.analytics.services.extractors.base import (
    BaseAnalyticsExtractor,
    _or_default,
)
from control_plane.features.notifications import Notifications

logger = get_logger(__name__)


def _notification_record_to_item(record: NotificationRecord) -> Dict[str, Any]:
    """Convert NotificationRecord to camelCase dict for process_items."""
    channels = getattr(record, "channels", []) or []
    channel_values = [c.value if hasattr(c, "value") else str(c) for c in channels]
    return {
        "content": getattr(record, "content", {}) or {},
        "renderedContent": getattr(record, "rendered_content", {}) or {},
        "notificationId": record.notification_id,
        "userId": record.user_id,
        "sentBy": record.sent_by or "",
        "status": record.status or "",
        "eventId": record.event_id or "",
        "isRead": record.is_read or False,
        "channels": channel_values,
        "deliveryAttempts": getattr(record, "delivery_attempts", []) or [],
        "errorMessage": record.error_message or "",
        "retryCount": record.retry_count or 0,
        "createdAt": record.created_at,
        "updatedAt": record.updated_at,
        "queuedAt": record.queued_at,
    }


class NotificationsAnalyticsExtractor(BaseAnalyticsExtractor):
    """
    Extracts notification analytics data from PostgreSQL via notification_repository.
    Uses updated_at_sec to capture both new and modified notifications.
    """

    GSI_UPDATED_AT = "TimeBasedUpdatedAtIndex"

    def __init__(self):
        super().__init__(
            table_name=_or_default(
                get_settings().analytics.notification_table_name, "notifications"
            ),
            entity_type="notification",
            gsi_name=self.GSI_UPDATED_AT,
        )
        self.time_attribute = "updatedAt"

    def get_items_in_time_range(
        self, start_timestamp: int, end_timestamp: int
    ) -> List[Dict[str, Any]]:
        records = Notifications().list_notifications_updated_in_range(
            start_timestamp, end_timestamp
        )
        logger.info(f"Found {len(records)} notifications updated in time range")
        return [_notification_record_to_item(r) for r in records]

    def get_all_items(self) -> List[Dict[str, Any]]:
        records = Notifications().list_all_notifications()
        return [_notification_record_to_item(r) for r in records]

    def get_time_range(self, hours: int = 1) -> Tuple[datetime, datetime, int, int]:
        """
        Override to use seconds instead of milliseconds.
        The notification table stores createdAt as Unix timestamps in SECONDS,
        not milliseconds like other tables.

        Args:
            hours: Number of hours to look back

        Returns:
            Tuple of (start_time, end_time, start_timestamp_seconds, end_timestamp_seconds)
        """
        now = datetime.now(timezone.utc)
        # Add 15-minute buffer to avoid missing late-arriving data
        end_time = now - timedelta(minutes=15)
        start_time = end_time - timedelta(hours=hours)
        # Use SECONDS (not milliseconds) for notification table
        start_timestamp = int(start_time.timestamp())
        end_timestamp = int(end_time.timestamp())

        logger.info(
            f"Time range filter (with 15min buffer): {start_time} to {end_time}"
        )
        logger.info(f"Timestamp range (seconds): {start_timestamp} to {end_timestamp}")
        return start_time, end_time, start_timestamp, end_timestamp

    # Supported notification channels - add new channels here as they are implemented
    NOTIFICATION_CHANNELS = ["in_app", "push", "email", "sms"]

    def _extract_rendered_values(
        self, rendered_content: Dict[str, Any], content: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Extract rendered values (title, message, navigation) from any available channel.
        Dynamically checks all supported channels and returns the first available values.

        Args:
            rendered_content: The renderedContent dict from the notification
            content: The original content dict (fallback)

        Returns:
            Dict with title, message, navigation_action, navigation_params
        """
        title = ""
        message = ""
        navigation = {}

        # Check each channel for rendered content (first available wins)
        for channel in self.NOTIFICATION_CHANNELS:
            channel_content = rendered_content.get(channel, {})
            if channel_content:
                # Get title (check common field names)
                if not title:
                    title = (
                        channel_content.get("title")
                        or channel_content.get("heading")  # push uses heading
                        or channel_content.get("subject")  # email might use subject
                        or ""
                    )
                # Get message (check common field names)
                if not message:
                    message = (
                        channel_content.get("message")
                        or channel_content.get("body")  # push/email might use body
                        or ""
                    )
                # Get navigation
                if not navigation:
                    navigation = channel_content.get("navigation", {})

        # Check top-level rendered_content for navigation (backward compatibility)
        if not navigation:
            navigation = rendered_content.get("navigation", {})

        # Fallback to original content if no rendered values found
        if not title:
            title = content.get("title", "")
        if not message:
            message = content.get("message", "")

        return {
            "title": title,
            "message": message,
            "navigation": navigation,
        }

    def process_items(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process notification items into analytics format.
        Flattens nested objects for CSV export.

        Args:
            items: Raw notification items (camelCase dicts from repository)

        Returns:
            Processed notification data ready for CSV export
        """
        notification_data = []

        for item in items:
            # Extract content fields
            content = item.get("content", {})

            # Extract rendered_content fields (use these as final values)
            rendered_content = item.get("renderedContent", {})

            # Dynamically extract rendered values from any available channel
            rendered_values = self._extract_rendered_values(rendered_content, content)
            navigation = rendered_values["navigation"]

            # Extract channels as comma-separated string
            channels = item.get("channels", [])
            channels_str = ",".join(channels) if channels else ""

            # Extract delivery attempts count
            delivery_attempts = item.get("deliveryAttempts", [])
            delivery_attempts_count = len(delivery_attempts)

            # Extract references from content as JSON string
            references = content.get("references", {})
            references_str = json.dumps(references) if references else ""

            # Extract navigation params as JSON string
            navigation_params = navigation.get("params", {})
            navigation_params_str = (
                json.dumps(navigation_params) if navigation_params else ""
            )

            notification_item = {
                "notification_id": item.get("notificationId", ""),
                "user_id": item.get("userId", ""),
                "sent_by": item.get("sentBy", ""),
                "status": item.get("status", ""),
                "event_id": item.get("eventId", ""),
                "channels": channels_str,
                "is_read": item.get("isRead", False),
                # Use rendered content for title/message (final rendered values)
                "title": rendered_values["title"],
                "message": rendered_values["message"],
                # Navigation fields
                "navigation_action": navigation.get("action", ""),
                "navigation_params": navigation_params_str,
                # References from content
                "references": references_str,
                # Error and retry tracking
                "error_message": item.get("errorMessage", ""),
                "retry_count": item.get("retryCount", 0),
                "delivery_attempts_count": delivery_attempts_count,
                # Timestamps
                "created_at": item.get("createdAt", ""),
                "updated_at": item.get("updatedAt", ""),
                "queued_at": item.get("queuedAt", ""),
                # Duration calculation
                "duration_seconds": self.calculate_duration_seconds(
                    item.get("createdAt", ""), item.get("updatedAt", "")
                ),
            }

            notification_data.append(notification_item)

        logger.info(f"Processed {len(notification_data)} notification records")
        return notification_data

    def get_fieldnames(self) -> List[str]:
        """Get CSV fieldnames for notification data."""
        return [
            "notification_id",
            "user_id",
            "sent_by",
            "status",
            "event_id",
            "channels",
            "is_read",
            "title",
            "message",
            "navigation_action",
            "navigation_params",
            "references",
            "error_message",
            "retry_count",
            "delivery_attempts_count",
            "created_at",
            "updated_at",
            "queued_at",
            "duration_seconds",
        ]
