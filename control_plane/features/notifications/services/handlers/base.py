"""Copied from ``libs/notifications/handlers/base_handler.py``; unchanged apart from imports."""

from abc import ABC, abstractmethod
from typing import Any, Dict

from control_plane.features.notifications.domain.data_models import NotificationConfig
from control_plane.features.notifications.services.templates import (
    NotificationTemplateConfig,
)


class BaseNotificationHandler(ABC):
    """Base class for all notification handlers"""

    def __init__(self):
        self.name = self.__class__.__name__

    @abstractmethod
    async def send(
        self,
        config: NotificationConfig,
        template_config: NotificationTemplateConfig,
        rendered_variables: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Send notification through this channel.

        Args:
            config: Notification configuration
            template_config: Template configuration for this notification type
            rendered_variables: Variables after template rendering

        Returns:
            Result dictionary with success status and details
        """
        pass

    @abstractmethod
    def validate_config(
        self, config: NotificationConfig, template_config: NotificationTemplateConfig
    ) -> bool:
        """
        Validate that the configuration is sufficient for this handler.

        Args:
            config: Notification configuration
            template_config: Template configuration

        Returns:
            True if valid, False otherwise
        """
        pass

    def get_channel_template(
        self, template_config: NotificationTemplateConfig
    ) -> Dict[str, Any]:
        """
        Get the template configuration specific to this channel.
        Should be overridden by each handler to return the appropriate template.

        Args:
            template_config: Full template configuration

        Returns:
            Channel-specific template configuration
        """
        return {}

    async def handle_error(
        self, error: Exception, config: NotificationConfig
    ) -> Dict[str, Any]:
        """
        Handle errors that occur during notification sending.

        Args:
            error: The exception that occurred
            config: Notification configuration

        Returns:
            Error result dictionary
        """
        return {
            "success": False,
            "handler": self.name,
            "error": str(error),
            "user_id": config.user_id,
        }
