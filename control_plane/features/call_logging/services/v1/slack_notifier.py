"""Copied from
``integrations/services/post_call_export/helpers/slack_notifier.py``. Changes:
``SLACK_WEBHOOK_URL``, ``ENVIRONMENT`` and ``TENANT_NAME`` come from Settings.
"""

from typing import Optional

import requests
import sentry_sdk
from libs.logging.logging import get_logger

from control_plane.config import get_settings

logger = get_logger(__name__)


class PostCallSlackNotifier:
    """
    Handles Slack webhook notifications for post-call CRM integration events.
    """

    def __init__(self, webhook_url: Optional[str] = None):
        settings = get_settings()
        secret = settings.notifications.slack_webhook_url
        self.webhook_url = webhook_url or (
            secret.get_secret_value() if secret else None
        )
        self.environment = settings.deployment.environment or "unknown"
        self.tenant = settings.deployment.tenant_name or "Tenant name not provided"

    def send_notification(self, message_data: dict):
        """Send notification to Slack webhook."""
        if not self.webhook_url:
            logger.warning("Slack webhook URL not configured, skipping notification")
            return

        try:
            response = requests.post(
                self.webhook_url,
                json=message_data,
                headers={"Content-Type": "application/json"},
                timeout=10,
            )
            response.raise_for_status()
            logger.debug("Post-call Slack notification sent successfully")
        except Exception as e:
            logger.error(f"Failed to send post-call Slack notification: {e}")
            with sentry_sdk.push_scope() as scope:
                scope.set_tag("component", "post_call_slack_notifier")
                scope.set_context("notification_data", message_data)
                sentry_sdk.capture_exception(e)

    def send_crm_save_success(
        self,
        session_id: str,
        tam_name: str,
        hcp_count: int,
        call_count: int,
        discussion_count: int,
        user_email: str,
        parent_call_id: str = "",
    ):
        """Send notification when a post-call note is successfully saved to CRM."""
        message = {
            "text": f"Post-Call CRM Save Successful - Session {session_id}",
            "blocks": [
                {
                    "type": "header",
                    "text": {
                        "type": "plain_text",
                        "text": "Post-Call CRM Save Successful",
                    },
                },
                {
                    "type": "section",
                    "fields": [
                        {
                            "type": "mrkdwn",
                            "text": f"*Session ID:*\n`{session_id}`",
                        },
                        {"type": "mrkdwn", "text": f"*TAM:*\n`{tam_name}`"},
                        {"type": "mrkdwn", "text": f"*User:*\n`{user_email}`"},
                        {
                            "type": "mrkdwn",
                            "text": f"*HCPs:*\n`{hcp_count}`",
                        },
                        {
                            "type": "mrkdwn",
                            "text": f"*Calls Created:*\n`{call_count}`",
                        },
                        {
                            "type": "mrkdwn",
                            "text": f"*Discussions Created:*\n`{discussion_count}`",
                        },
                        {
                            "type": "mrkdwn",
                            "text": f"*Parent Call ID:*\n`{parent_call_id or 'N/A'}`",
                        },
                    ],
                },
                {
                    "type": "context",
                    "elements": [
                        {
                            "type": "mrkdwn",
                            "text": f"Environment: `{self.environment}` | Tenant: `{self.tenant}`",
                        }
                    ],
                },
            ],
        }
        self.send_notification(message)

    def send_crm_save_failure(
        self,
        session_id: str,
        user_email: str,
        error_message: str,
    ):
        """Send notification when a post-call CRM save fails."""
        truncated_error = (
            error_message[:500] if len(error_message) > 500 else error_message
        )
        message = {
            "text": f"Post-Call CRM Save Failed - Session {session_id}",
            "blocks": [
                {
                    "type": "header",
                    "text": {
                        "type": "plain_text",
                        "text": "Post-Call CRM Save Failed",
                    },
                },
                {
                    "type": "section",
                    "fields": [
                        {
                            "type": "mrkdwn",
                            "text": f"*Session ID:*\n`{session_id}`",
                        },
                        {"type": "mrkdwn", "text": f"*User:*\n`{user_email}`"},
                    ],
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Error:*\n```{truncated_error}```",
                    },
                },
                {
                    "type": "context",
                    "elements": [
                        {
                            "type": "mrkdwn",
                            "text": f"Environment: `{self.environment}` | Tenant: `{self.tenant}`",
                        }
                    ],
                },
            ],
        }
        self.send_notification(message)
