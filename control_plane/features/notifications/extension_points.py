"""
Abstract interface for device/push notification registration and sending.
Tenant implementations live in libs.tenant_configs.<tenant_id>.notifications.

Copied from ``libs/tenant_contract/notifications.py`` as a client-pack extension
point (socket): core asks the deployment's (or the named tenant's) pack for it
through ``client_extensions(tenant).get(...)``. Changes: the class name; methods
unchanged.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

TENANT_EMAIL_CONFIG_KEY = "tenant_email_config"


class NotificationChannels(ABC):
    """Handles tenant-specific device token registration and push notification delivery."""

    def get_email_config(self, tenant_name: str) -> Dict[str, Any]:
        """Return the email configuration dict for this tenant.

        Reads the ``tenant_email_config`` row from ``tenant_settings``. This is
        identical for every tenant, so it lives here as the default rather than
        being reimplemented per tenant. Override only for a non-DB source.

        Keys consumed by the email pipeline (all optional):
            SES_SENDER_EMAIL, RECIPIENT_EMAIL_DOMAIN, TEST_RECIPIENT_EMAILS,
            PROD_HARNESS_APP_URL, SSO_PROVIDER_NAME, SUPPORT_EMAIL
        """
        try:
            from libs.database.tenant_settings_repository import (
                get_tenant_setting_by_key,
            )

            return get_tenant_setting_by_key(tenant_name, TENANT_EMAIL_CONFIG_KEY) or {}
        except Exception:
            logger.warning(
                "NotificationProvider | failed to load %s for tenant=%s",
                TENANT_EMAIL_CONFIG_KEY,
                tenant_name,
            )
            return {}

    def get_email_template(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Return the tenant's email template for *event_id*, or None.

        The returned dict uses the same shape as ``NotificationTemplateConfig.email``:
        ``{"subject": ..., "text_body": ..., "html_body": ...}`` where each value
        is a callable (or plain string) the renderer can resolve.

        Email copy is tenant-owned — subject lines, body text, and branding all
        differ per tenant, so shared code holds none of it. Returning None means
        the tenant ships no template for this event.
        """
        return None

    @abstractmethod
    async def register_device(self, user_id: str, device_token: str) -> Optional[str]:
        """
        Register a device token and return the SNS endpoint ARN.

        Returns the ARN string on success, or None if registration is not
        applicable or fails non-critically.
        """
        ...

    @abstractmethod
    async def send_push(
        self,
        user_id: str,
        tokens: List[str],
        notification_data: Dict[str, Any],
        push_template: Dict[str, Any],
        handler_name: str,
        notification_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Send a push notification to the user.

        Args:
            user_id: The user identifier.
            tokens: List of device tokens / SNS endpoint ARNs.
            notification_data: Rendered notification payload (title, body, data).
            push_template: Raw push template config (sound, screen, etc.).
            handler_name: Name of the calling handler (for response tagging).
            notification_id: Optional notification ID for deduplication/tracking.

        Returns a result dict compatible with PushNotificationHandler.send() output.
        """
        ...
