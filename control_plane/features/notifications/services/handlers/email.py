"""
EmailNotificationHandler — sends email via AWS SES as a first-class notification channel.

Destination gating (roster emails are dev-only while under active testing):
  - ALL environments → TEST_RECIPIENT_EMAILS; no mail ever reaches real recipients.

To widen to qa/prod: restore env-conditional routing in `send()` and lift the
env guard in DataIngestionProcessor._enqueue_roster_emails_if_needed().

Copied from ``libs/notifications/handlers/email_handler.py``. Changes: the
email is sent through ``control_plane.connectors.notifications.SesEmailSender``
(a recorded copy of the old SES client and send call: same SES v2 request,
UTF-8 charsets, credentials and region); the tenant fallback comes from
Settings (``deployment.tenant_name``); dropped the unused module-level
``ENVIRONMENT`` read.
"""

from __future__ import annotations

import html
from typing import Any, Dict

from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.connectors.notifications import SesEmailSender
from control_plane.features.notifications.domain.data_models import NotificationConfig
from control_plane.features.notifications.extension_points import NotificationChannels
from control_plane.features.notifications.services.handlers.base import (
    BaseNotificationHandler,
)
from control_plane.features.notifications.services.templates import (
    NotificationTemplateConfig,
)
from control_plane.tenancy import client_extensions

logger = get_logger(__name__)


def _get_tenant_name(config: NotificationConfig) -> str:
    """Resolve the tenant name from the notification config or the deployment."""
    return (config.tenant_id or get_settings().deployment.tenant_name).strip().lower()


def _get_notification_provider(tenant_name: str):
    """Return the NotificationProvider for *tenant_name*, or None on failure."""
    if not tenant_name:
        return None
    try:
        return client_extensions(tenant_name).get(NotificationChannels)
    except Exception:
        logger.warning(
            "email_handler | could not resolve notification provider for tenant=%s",
            tenant_name,
        )
        return None


class EmailNotificationHandler(BaseNotificationHandler):
    """Handler for email notifications via AWS SES v2."""

    def __init__(self):
        super().__init__()
        self._ses_client = None  # lazily initialised on first send

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get_client(self):
        if self._ses_client is None:
            self._ses_client = SesEmailSender()
        return self._ses_client

    @staticmethod
    def _render_template(template_func, variables: Dict[str, Any]) -> str:
        """Render a Jinja2 template callable (or plain string) with variables."""
        from control_plane.features.notifications.domain.template_engine import (
            TemplateEngine,  # local import avoids circular
        )

        if callable(template_func):
            result = template_func(variables)
        elif isinstance(template_func, str):
            result = template_func
        else:
            result = str(template_func) if template_func else ""

        # Second pass: resolve any {{ }} left in the rendered string
        if result and "{{" in result and "}}" in result:
            result = TemplateEngine.render(result, variables)

        return result

    # ── BaseNotificationHandler interface ─────────────────────────────────────

    def get_channel_template(
        self, template_config: NotificationTemplateConfig
    ) -> Dict[str, Any]:
        """Return the email-specific sub-config from the template, or {}."""
        return template_config.email or {}

    def validate_config(
        self, config: NotificationConfig, template_config: NotificationTemplateConfig
    ) -> bool:
        """Config is valid when we have an email template and a user identifier."""
        if not self.get_channel_template(template_config):
            return False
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
        """Send an email notification via AWS SES v2.

        ``rendered_variables`` must include ``recipient_email`` — the intended address
        of the user (used for body personalisation and logging only).  Delivery is
        always redirected to TEST_RECIPIENT_EMAILS until roster emails are approved
        for wider rollout.
        """
        try:
            email_template = self.get_channel_template(template_config)
            if not email_template:
                return await self.handle_error(
                    ValueError("No email template configuration found"), config
                )

            # ── Resolve tenant email config from the provider ─────────────────
            tenant_name = _get_tenant_name(config)
            provider = _get_notification_provider(tenant_name)
            email_config: dict[str, Any] = (
                provider.get_email_config(tenant_name) if provider else {}
            )

            ses_sender_email: str = (email_config.get("SES_SENDER_EMAIL") or "").strip()
            # Drop blank/whitespace-only entries so a misconfigured
            # TEST_RECIPIENT_EMAILS like [""] is treated the same as an empty
            # list, rather than silently passing validation below and reaching
            # SES as a blank "To" address.
            to_addresses: list[str] = [
                addr.strip()
                for addr in (email_config.get("TEST_RECIPIENT_EMAILS") or [])
                if addr and addr.strip()
            ]

            # ── Fail fast on missing tenant config ────────────────────────────
            # Nothing is defaulted in code, so an unseeded tenant_email_config row
            # would otherwise reach SES as From=""/To=[] and surface as an opaque
            # AWS error. Report the actual cause instead.
            missing = [
                key
                for key, value in (
                    ("SES_SENDER_EMAIL", ses_sender_email),
                    ("TEST_RECIPIENT_EMAILS", to_addresses),
                )
                if not value
            ]
            if missing:
                return await self.handle_error(
                    ValueError(
                        f"tenant_email_config for tenant '{tenant_name}' is missing "
                        f"or incomplete: {', '.join(missing)}"
                    ),
                    config,
                )

            # ── Augment variables with env-specific helpers before rendering ──
            render_vars = {
                # Always [TEST] while delivery is restricted to TEST_RECIPIENT_EMAILS
                "test_prefix": "[TEST] ",
                **rendered_variables,
            }

            # ── Render subject / bodies ───────────────────────────────────────
            subject = self._render_template(email_template.get("subject"), render_vars)
            text_body = self._render_template(
                email_template.get("text_body"), render_vars
            )
            # Roster-sourced fields (first_name, last_name, unix_id, recipient_email,
            # etc.) are user-controlled and must not inject markup into the HTML body.
            # Escape every string value before passing vars to the HTML renderer so
            # that any angle brackets, ampersands, or quotes are neutralised.
            html_render_vars = {
                k: html.escape(v) if isinstance(v, str) else v
                for k, v in render_vars.items()
            }
            html_body = self._render_template(
                email_template.get("html_body"), html_render_vars
            )

            # ── Resolve destination ───────────────────────────────────────────
            recipient_email: str | None = rendered_variables.get("recipient_email")
            if not recipient_email:
                return await self.handle_error(
                    ValueError("rendered_variables must include 'recipient_email'"),
                    config,
                )

            logger.info(
                "email_handler | dev-only mode — intended=%s delivering to TEST_RECIPIENT_EMAILS",
                recipient_email,
            )

            # ── Send via SES v2 ───────────────────────────────────────────────
            # Charset must be explicit: SES v2 does not default to UTF-8 when
            # the field is omitted, leaving non-ASCII chars (em dash, box-drawing
            # lines, middle dots used in roster templates) to be treated as 7-bit
            # ASCII, which causes rejection or garbled delivery.
            ses = self._get_client()
            message_id = ses.send(
                sender=ses_sender_email,
                to=to_addresses,
                subject=subject,
                text_body=text_body,
                html_body=html_body,
            )
            logger.info(
                "email_handler | sent | user=%s recipient=%s to=%s message_id=%s",
                config.user_id,
                recipient_email,
                to_addresses,
                message_id,
            )

            return {
                "success": True,
                "handler": self.name,
                "user_id": config.user_id,
                "message_id": message_id,
                "recipient_email": recipient_email,
                "to_addresses": to_addresses,
                "rendered_content": {
                    "subject": subject,
                    "text_body": text_body,
                    "html_body": html_body,
                },
            }

        except Exception as exc:
            logger.exception(
                "email_handler | failed | user=%s",
                config.user_id,
            )
            return await self.handle_error(exc, config)
