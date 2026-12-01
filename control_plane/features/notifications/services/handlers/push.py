"""Push notifications via AWS SNS.

Copied from ``libs/notifications/handlers/push_handler.py``. Changes: the SNS
platform application ARN comes from Settings
(``notifications.sns_platform_application_arn``; ``not-provided`` already
counts as unset, as the old check did). Dropped the unused module-level
``ENVIRONMENT`` read.
"""

import json
import logging
from typing import Any, Dict

import boto3
from botocore.exceptions import ClientError

from control_plane.config import get_settings
from control_plane.features.notifications.domain.data_models import NotificationConfig
from control_plane.features.notifications.extension_points import NotificationChannels
from control_plane.features.notifications.services.handlers.base import (
    BaseNotificationHandler,
)
from control_plane.features.notifications.services.templates import (
    NotificationTemplateConfig,
)
from control_plane.tenancy import client_extensions

logger = logging.getLogger(__name__)


class PushNotificationHandler(BaseNotificationHandler):
    """Handler for push notifications via AWS SNS"""

    def __init__(self):
        super().__init__()
        self.sns = boto3.client(
            "sns",
        )

    def get_channel_template(
        self, template_config: NotificationTemplateConfig
    ) -> Dict[str, Any]:
        """Get push notification template configuration"""
        return template_config.push or {}

    def validate_config(
        self, config: NotificationConfig, template_config: NotificationTemplateConfig
    ) -> bool:
        """Validate push notification configuration"""
        push_template = self.get_channel_template(template_config)

        # Must have push template configured
        if not push_template:
            return False

        # Must have user_id at minimum (tokens can be looked up or missing)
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
        """Send push notification via AWS SNS"""
        try:
            push_template = self.get_channel_template(template_config)

            if not push_template:
                return await self.handle_error(
                    ValueError("No push template configuration found"), config
                )

            # Render templates
            heading = self._render_template(
                push_template.get("heading"), rendered_variables
            )
            body = self._render_template(push_template.get("body"), rendered_variables)

            # Get device tokens
            tokens = config.tokens or await self._get_user_tokens(config.user_id)

            if not tokens:
                # No tokens found - this is common for users who haven't enabled push notifications
                # Don't treat this as an error, just report as successful but with no delivery
                return {
                    "success": True,  # Changed to True - missing tokens is not an error
                    "handler": self.name,
                    "total_tokens": 0,
                    "successful": 0,
                    "failed": 0,
                    "results": [],
                    "user_id": config.user_id,
                    "note": "No device tokens found - user may not have push notifications enabled",
                    "rendered_content": {
                        "title": heading,
                        "body": body,
                    },
                }

            # Render template params if they exist
            rendered_params = {}
            template_params = push_template.get("params", {})
            if template_params:
                for key, value in template_params.items():
                    rendered_params[key] = self._render_template(
                        value, rendered_variables
                    )

            # Prepare notification payload
            notification_data = {
                "title": heading,
                "body": body,
                "data": {
                    "screen": push_template.get("screen", ""),
                    "params": rendered_params,
                    "channel_id": push_template.get("channel_id", ""),
                    "group": push_template.get("group", ""),
                    "notification_id": notification_id,  # Add notification ID
                },
            }

            # Add custom data from variables if provided
            if config.variables:
                notification_data["data"].update(
                    config.variables.model_dump(exclude_none=True)
                )

            # Delegate to tenant-specific provider when tenant_id is available
            if config.tenant_id:
                try:
                    provider = client_extensions(config.tenant_id).get(
                        NotificationChannels
                    )
                    return await provider.send_push(
                        user_id=config.user_id,
                        tokens=tokens,
                        notification_data=notification_data,
                        push_template=push_template,
                        handler_name=self.name,
                        notification_id=notification_id,
                    )
                except LookupError:
                    logger.warning(
                        "No notification provider for tenant %s — falling back to direct SNS",
                        config.tenant_id,
                    )

            results = []
            for token in tokens:
                try:
                    result = await self._send_to_token(
                        token, notification_data, push_template
                    )
                    results.append(result)
                except Exception as e:
                    results.append({"token": token, "success": False, "error": str(e)})

            successful = sum(1 for r in results if r.get("success", False))

            return {
                "success": successful > 0,
                "handler": self.name,
                "total_tokens": len(tokens),
                "successful": successful,
                "failed": len(tokens) - successful,
                "results": results,
                "user_id": config.user_id,
                "rendered_content": {
                    "title": heading,
                    "body": body,
                },
            }

        except Exception as e:
            return await self.handle_error(e, config)

    async def _send_to_token(
        self,
        token: str,
        notification_data: Dict[str, Any],
        push_template: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Send notification to a single device token"""
        try:
            # Prepare the APNS payload using the new format
            alert_message = (
                f"{notification_data['title']}: {notification_data['body']}"
                if notification_data["body"]
                else notification_data["title"]
            )

            apns_payload = {
                "aps": {
                    "alert": alert_message,
                    "sound": push_template.get("ios_sound", "default"),
                    "content-available": 1,
                }
            }

            # Add navigation URL if provided in notification data
            nav_url = None
            if notification_data.get("data"):
                # Check for URL in direct data
                nav_url = notification_data["data"].get("url")
                # Also check in params (from template rendering)
                if not nav_url and notification_data["data"].get("params"):
                    nav_url = notification_data["data"]["params"].get("url")

            if nav_url:
                apns_payload["nav"] = {"url": nav_url}

            # Add custom data from notification_data if available
            if notification_data.get("data"):
                apns_payload.update(notification_data["data"])

            # Create platform-specific message
            apn_key = "APNS"

            message = {
                "default": notification_data["body"]
                or notification_data["title"],  # Required fallback message
                apn_key: json.dumps(apns_payload),
            }

            # Check if SNS platform application is configured
            platform_application_arn = (
                get_settings().notifications.sns_platform_application_arn
            )

            if (
                not platform_application_arn
                or platform_application_arn == "not-provided"
            ):
                # For testing/development: simulate successful notification
                return {
                    "token": token,
                    "success": True,
                    "message_id": "simulated-message-id",
                    "note": "SNS platform application not configured - notification simulated",
                    "payload": message,
                }

            # For now, assume token is actually an endpoint ARN
            # In production, you would need to create endpoints from device tokens
            endpoint_arn = token

            try:
                response = self.sns.publish(
                    TargetArn=endpoint_arn,
                    Message=json.dumps(message),
                    MessageStructure="json",
                )
            except ClientError as e:
                error_code = e.response.get("Error", {}).get("Code")
                return {
                    "token": token,
                    "success": False,
                    "error": f"Failed to publish to SNS: {str(e)}",
                    "error_code": error_code,
                }

            return {
                "token": token,
                "success": True,
                "message_id": response.get("MessageId"),
                "response": response,
            }

        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code")
            if error_code in ["EndpointDisabled", "InvalidParameter"]:
                # Token is invalid, should be removed from database
                await self._invalidate_token(token)

            return {
                "token": token,
                "success": False,
                "error": str(e),
                "error_code": error_code,
            }

    async def _get_user_tokens(self, user_id: str) -> list:
        """Get push tokens for a user from database"""
        # TODO: Implement database lookup for user push tokens
        # This would typically query a user_devices or push_tokens table
        return []

    async def _invalidate_token(self, token: str):
        """Mark a push token as invalid in the database"""
        # TODO: Implement token invalidation logic
        # This would typically update or delete the token from the database
        pass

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
