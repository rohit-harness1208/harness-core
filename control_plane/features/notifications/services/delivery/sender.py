"""
Notification Sender

Handles the core logic of sending notifications via different channels.

Copied from ``processors/notification_processors/notification_sender.py``; unchanged apart from imports.
"""

from typing import Dict, List

import sentry_sdk
from libs.logging.logging import get_logger
from libs.sentry import capture_exception

from control_plane.features.notifications.domain.data_models import (
    NotificationConfig,
    NotificationMethod,
)
from control_plane.features.notifications.services.delivery.variables import (
    VariableResolver,
)
from control_plane.features.notifications.services.handlers.email import (
    EmailNotificationHandler,
)
from control_plane.features.notifications.services.handlers.inapp import (
    InAppNotificationHandler,
)
from control_plane.features.notifications.services.handlers.push import (
    PushNotificationHandler,
)
from control_plane.features.notifications.services.templates import (
    get_notification_template,
)

logger = get_logger(__name__)


class NotificationSender:
    """Handles sending notifications through various channels."""

    def __init__(self):
        self.push_handler = PushNotificationHandler()
        self.inapp_handler = InAppNotificationHandler()
        self.email_handler = EmailNotificationHandler()
        self.variable_resolver = VariableResolver()

    async def send_notification(
        self,
        config: NotificationConfig,
        methods: List[NotificationMethod],
        notification_id: str = None,
    ) -> Dict:
        """
        Send a single notification.

        Args:
            config: Notification configuration
            methods: List of notification methods to use
            notification_id: Optional notification ID

        Returns:
            Processing results
        """
        event_id_str = (
            config.event_id.value
            if hasattr(config.event_id, "value")
            else str(config.event_id)
            if config.event_id
            else ""
        )

        with sentry_sdk.start_span(
            op="notification.send",
            name=f"send.{event_id_str or 'unknown'}",
        ) as send_span:
            send_span.set_data("user_id", str(config.user_id))
            send_span.set_data("event_id", event_id_str)
            send_span.set_data("methods", [method.value for method in methods])
            try:
                # Get template configuration
                template_config = get_notification_template(event_id_str)

                if not template_config:
                    error_msg = f"No template found for event {event_id_str}"
                    logger.error(error_msg)
                    return {
                        "success": False,
                        "error": error_msg,
                        "user_id": config.user_id,
                    }

                # Prepare variables for template rendering
                variables = await self.variable_resolver.prepare_variables(config)

                # Process each notification method
                results = {}

                for method in methods:
                    if method == NotificationMethod.PUSH:
                        results[method.value] = await self._send_push_notification(
                            config, template_config, variables, notification_id
                        )

                    elif method == NotificationMethod.IN_APP:
                        results[method.value] = await self._send_inapp_notification(
                            config, template_config, variables, notification_id
                        )

                    elif method == NotificationMethod.EMAIL:
                        results[method.value] = await self._send_email_notification(
                            config, template_config, variables, notification_id
                        )

                    else:
                        results[method.value] = {
                            "success": False,
                            "error": f"Unsupported method {method.value}",
                            "user_id": config.user_id,
                        }

                # Calculate overall success
                successful_methods = sum(
                    1 for result in results.values() if result.get("success", False)
                )
                send_span.set_data("successful_methods", successful_methods)

                # Collect rendered content from all handlers
                rendered_content = {}
                for method_name, result in results.items():
                    if "rendered_content" in result:
                        rendered_content[method_name] = result["rendered_content"]

                return {
                    "success": successful_methods > 0,
                    "total_methods": len(methods),
                    "successful_methods": successful_methods,
                    "failed_methods": len(methods) - successful_methods,
                    "results": results,
                    "rendered_content": rendered_content,
                    "user_id": config.user_id,
                    "event_id": event_id_str if config.event_id else None,
                }

            except Exception as e:
                logger.error(f"Error processing notification: {e}")
                capture_exception(
                    e,
                    tags={
                        "component": "notification_sender",
                        "error_type": "notification_processing",
                    },
                    extra={
                        "user_id": str(config.user_id),
                        "event_id": event_id_str if config.event_id else None,
                    },
                )
                return {
                    "success": False,
                    "error": str(e),
                    "user_id": config.user_id,
                    "event_id": event_id_str if config.event_id else None,
                }

    async def _send_push_notification(
        self, config, template_config, variables, notification_id
    ) -> Dict:
        """Send push notification."""
        with sentry_sdk.start_span(op="notification.deliver", name="push"):
            if not self.push_handler.validate_config(config, template_config):
                return {
                    "success": False,
                    "error": "Invalid configuration for push notifications",
                    "user_id": config.user_id,
                }

            try:
                return await self.push_handler.send(
                    config, template_config, variables, notification_id
                )
            except Exception as e:
                logger.error(f"Failed to send push notification: {e}")
                return {
                    "success": False,
                    "error": str(e),
                    "user_id": config.user_id,
                }

    async def _send_inapp_notification(
        self, config, template_config, variables, notification_id
    ) -> Dict:
        """Send in-app notification."""
        with sentry_sdk.start_span(op="notification.deliver", name="in_app"):
            if not self.inapp_handler.validate_config(config, template_config):
                return {
                    "success": False,
                    "error": "Invalid configuration for in-app notifications",
                    "user_id": config.user_id,
                }

            try:
                return await self.inapp_handler.send(
                    config, template_config, variables, notification_id
                )
            except Exception as e:
                logger.error(f"Failed to send in-app notification: {e}")
                return {
                    "success": False,
                    "error": str(e),
                    "user_id": config.user_id,
                }

    async def _send_email_notification(
        self, config, template_config, variables, notification_id
    ) -> Dict:
        """Send email notification via AWS SES."""
        if not self.email_handler.validate_config(config, template_config):
            return {
                "success": False,
                "error": "Invalid configuration for email notifications",
                "user_id": config.user_id,
            }

        try:
            return await self.email_handler.send(
                config, template_config, variables, notification_id
            )
        except Exception as e:
            logger.error(f"Failed to send email notification: {e}")
            return {
                "success": False,
                "error": str(e),
                "user_id": config.user_id,
            }
