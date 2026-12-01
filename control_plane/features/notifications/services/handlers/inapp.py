"""Copied from ``libs/notifications/handlers/inapp_handler.py``; unchanged apart from imports."""

import time
from typing import Any, Dict

from libs.data_models.notification.notification_table_models import NotificationChannel
from libs.logging.logging import get_logger

from control_plane.features.notifications.domain.data_models import NotificationConfig
from control_plane.features.notifications.services.handlers.base import (
    BaseNotificationHandler,
)
from control_plane.features.notifications.services.table import NotificationTableService
from control_plane.features.notifications.services.templates import (
    NotificationTemplateConfig,
)

logger = get_logger(__name__)


class InAppNotificationHandler(BaseNotificationHandler):
    """Handler for in-app notifications via database storage"""

    def __init__(self):
        super().__init__()
        self.notification_table_service = NotificationTableService()

    def get_channel_template(
        self, template_config: NotificationTemplateConfig
    ) -> Dict[str, Any]:
        """Get in-app notification template configuration"""
        return template_config.inapp or {}

    def validate_config(
        self, config: NotificationConfig, template_config: NotificationTemplateConfig
    ) -> bool:
        """Validate in-app notification configuration"""
        inapp_template = self.get_channel_template(template_config)

        # Must have in-app template configured
        if not inapp_template:
            return False

        # Must have user_id for in-app notifications
        if not config.user_id:
            return False

        return True

    async def send(
        self,
        config: NotificationConfig,
        template_config: NotificationTemplateConfig,
        rendered_variables: Dict[str, Any],
        notification_id: str = None,
    ) -> Dict[str, Any]:
        """Send in-app notification by updating existing database record"""
        try:
            inapp_template = self.get_channel_template(template_config)

            if not inapp_template:
                return await self.handle_error(
                    ValueError("No in-app template configuration found"), config
                )

            # Render templates
            title = self._render_template(
                inapp_template.get("title"), rendered_variables
            )
            message = self._render_template(
                inapp_template.get("message"), rendered_variables
            )

            # Render navigation if present
            navigation = None
            nav_config = inapp_template.get("navigation")
            if nav_config:
                params = {}
                params_config = nav_config.get("params", {})
                # params_config is now a dict with template values
                for param_name, param_template in params_config.items():
                    params[param_name] = self._render_template(
                        param_template, rendered_variables
                    )

                # Build navigation object
                navigation = {
                    "action": nav_config.get("action"),
                    "params": params,
                }

                # Render URL template if present
                url_template = nav_config.get("url")
                if url_template:
                    navigation["url"] = self._render_template(
                        url_template, rendered_variables
                    )

            # Prepare in-app specific content to add to existing notification record
            inapp_content = {
                "inapp_title": title,
                "inapp_message": message,
                "inapp_metadata": {
                    "icon": inapp_template.get("icon", ""),
                    "action_url": inapp_template.get("action_url", ""),
                    "category": inapp_template.get("category", "general"),
                    "priority": inapp_template.get("priority", "normal"),
                    "expires_at": inapp_template.get("expires_at"),
                },
                "navigation": navigation,
            }

            # If notification_id is provided, update the existing record
            if notification_id:
                # Get existing notification to merge content
                existing_notification = (
                    self.notification_table_service.get_notification(notification_id)
                )
                if existing_notification:
                    # Merge in-app content with existing content
                    updated_content = existing_notification.content.copy()
                    updated_content.update(inapp_content)

                    # Update the existing record with in-app content
                    try:
                        # Update the notification with in-app rendered content
                        # Convert status to enum if it's a string
                        from libs.data_models.notification.notification_table_models import (
                            NotificationStatus,
                        )

                        current_status = existing_notification.status
                        if isinstance(current_status, str):
                            current_status = NotificationStatus(current_status)

                        self.notification_table_service.update_notification_status(
                            notification_id=notification_id,
                            status=current_status,  # Keep existing status
                            rendered_content={
                                **existing_notification.rendered_content,
                                "in_app": inapp_content,
                            },
                            delivery_attempt={
                                "timestamp": int(time.time()),
                                "channel": "in_app",
                                "success": True,
                                "method": "database_storage",
                                "rendered_content": inapp_content,
                            },
                        )

                        delivery_attempt = {
                            "timestamp": int(time.time()),
                            "channel": "in_app",
                            "success": True,
                            "method": "database_storage",
                            "notification_id": notification_id,
                            "rendered_content": inapp_content,
                        }
                    except Exception as update_error:
                        logger.error(
                            f"Failed to update existing notification {notification_id}: {update_error}"
                        )
                        delivery_attempt = {
                            "timestamp": int(time.time()),
                            "channel": "in_app",
                            "success": False,
                            "method": "database_storage",
                            "error": f"Failed to update notification: {str(update_error)}",
                        }
                else:
                    # Fallback if notification not found
                    delivery_attempt = {
                        "timestamp": int(time.time()),
                        "channel": "in_app",
                        "success": False,
                        "method": "database_storage",
                        "error": "Original notification record not found",
                    }
            else:
                # No notification_id provided - create our own notification record
                try:
                    # Create a new notification record for this in-app notification
                    notification_record = (
                        self.notification_table_service.create_notification_record(
                            user_id=config.user_id,
                            channels=[NotificationChannel.IN_APP],
                            content={
                                "title": title,
                                "message": message,
                                **inapp_content,
                            },
                            event_id=(
                                config.event_id.value
                                if hasattr(config.event_id, "value")
                                else (
                                    str(config.event_id)
                                    if config.event_id
                                    else "custom.notification"
                                )
                            ),
                            sent_by=None,
                            save=getattr(
                                config, "save", True
                            ),  # Use config.save if available, default True
                        )
                    )

                    notification_id = notification_record.notification_id

                    delivery_attempt = {
                        "timestamp": int(time.time()),
                        "channel": "in_app",
                        "success": True,
                        "method": "database_storage",
                        "notification_id": notification_id,
                        "rendered_content": inapp_content,
                    }

                except Exception as create_error:
                    # If we can't create a record, still report success but note the issue
                    delivery_attempt = {
                        "timestamp": int(time.time()),
                        "channel": "in_app",
                        "success": True,  # Still successful delivery, just no DB record
                        "method": "database_storage",
                        "error": f"Failed to create notification record: {str(create_error)}",
                        "rendered_content": inapp_content,
                    }

            return {
                "success": delivery_attempt.get("success", False),
                "handler": self.name,
                "notification_id": notification_id,
                "user_id": config.user_id,
                "title": title,
                "message": message,
                "rendered_content": {
                    "title": title,
                    "message": message,
                    "navigation": navigation,
                },
                "delivery_attempt": delivery_attempt,
            }

        except Exception as e:
            return await self.handle_error(e, config)

    def _render_template(self, template_func, variables: Dict[str, Any]) -> str:
        """Render a template function with variables, including nested templates"""
        from control_plane.features.notifications.domain.template_engine import (
            TemplateEngine,
        )

        if callable(template_func):
            result = template_func(variables)
        elif isinstance(template_func, str):
            result = template_func
        else:
            result = str(template_func) if template_func else ""

        # Second pass: render any template syntax in the result itself
        # This allows users to include {{ variable }} in their title/message
        if result and "{{" in result and "}}" in result:
            result = TemplateEngine.render(result, variables)

        return result
