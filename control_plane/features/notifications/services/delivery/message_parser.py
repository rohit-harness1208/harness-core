"""
Message Parser

Handles parsing of notification messages from different formats.

Copied from ``processors/notification_processors/message_parser.py``; unchanged apart from imports.
"""

import json
from typing import Dict, List, Optional, Tuple

from libs.data_models.notification.notification_table_models import NotificationChannel
from libs.logging.logging import get_logger

from control_plane.features.notifications.domain.data_models import (
    MessageMap,
    NotificationConfig,
    NotificationMethod,
)

logger = get_logger(__name__)


class MessageParser:
    """Parses SQS messages into notification configurations."""

    @staticmethod
    def parse_message(
        message: Dict,
    ) -> Tuple[NotificationConfig, List[NotificationMethod], Optional[str]]:
        """
        Parse SQS message into notification config, methods, and notification_id.

        Returns:
            Tuple of (config, methods, notification_id)
        """
        body = json.loads(message.get("Body", "{}"))

        # Handle legacy format
        if "config" in body and "methods" in body:
            return MessageParser._parse_legacy_format(body)

        # Handle new simplified format
        return MessageParser._parse_simplified_format(body)

    @staticmethod
    def _parse_legacy_format(
        body: Dict,
    ) -> Tuple[NotificationConfig, List[NotificationMethod], Optional[str]]:
        """Parse legacy message format."""
        config_data = body.get("config", {})
        methods_data = body.get("methods", [])
        notification_id = body.get("notification_id")

        config = NotificationConfig(**config_data)
        methods = [NotificationMethod(method) for method in methods_data]

        return config, methods, notification_id

    @staticmethod
    def _parse_simplified_format(
        body: Dict,
    ) -> Tuple[NotificationConfig, List[NotificationMethod], Optional[str]]:
        """Parse new simplified message format."""
        user_id = body.get("user_id")
        tenant_id = body.get("tenant_id")
        channels = body.get("channels", [])
        variables = body.get("variables", {})
        title = body.get("title", "")
        message_text = body.get("message", "")
        event_id_str = body.get("event_id")
        notification_id = body.get("notification_id")

        # Convert event_id string to MessageMap enum
        event_id = (
            MessageMap(event_id_str) if event_id_str else MessageMap.CUSTOM_NOTIFICATION
        )

        # Create NotificationConfig from simplified data
        config = NotificationConfig(
            user_id=user_id,
            tenant_id=tenant_id,
            event_id=event_id,
            tokens=[],  # Will be fetched per user
            title=title,
            message=message_text,
            variables=None,
            references=variables,  # Use variables as references for template rendering
        )

        # Convert channels to methods
        methods = MessageParser._map_channels_to_methods(channels)

        return config, methods, notification_id

    @staticmethod
    def _map_channels_to_methods(channels: List[str]) -> List[NotificationMethod]:
        """Map channel names to notification methods."""
        methods = []
        for channel in channels:
            if channel == "push":
                methods.append(NotificationMethod.PUSH)
            elif channel == "in_app":
                methods.append(NotificationMethod.IN_APP)
            elif channel == "email":
                methods.append(NotificationMethod.EMAIL)
        return methods

    @staticmethod
    def map_methods_to_channels(
        methods: List[NotificationMethod],
    ) -> List[NotificationChannel]:
        """Map notification methods to database channels."""
        channels = []
        for method in methods:
            if method == NotificationMethod.PUSH:
                channels.append(NotificationChannel.PUSH)
            elif method == NotificationMethod.IN_APP:
                channels.append(NotificationChannel.IN_APP)
            elif method == NotificationMethod.EMAIL:
                channels.append(NotificationChannel.EMAIL)

        return channels or [NotificationChannel.PUSH]  # Default fallback
