"""Notification templates per event, plus the client's email templates.

Copied from ``libs/notifications/templates.py``. Changes: the tenant comes
from Settings (``deployment.tenant_name``).
"""

from typing import Any, Dict, Optional

from control_plane.config import get_settings
from control_plane.features.notifications.domain.data_models import MessageMap
from control_plane.features.notifications.domain.template_engine import template
from control_plane.features.notifications.extension_points import NotificationChannels
from control_plane.tenancy import client_extensions


class NotificationTemplateConfig:
    """Configuration for a single notification template"""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        push: Optional[Dict[str, Any]] = None,
        inapp: Optional[Dict[str, Any]] = None,
        email: Optional[Dict[str, Any]] = None,
    ):
        self.config = config or {}
        self.push = push
        self.inapp = inapp
        # email template keys: "subject", "text_body", "html_body" (all Jinja2 strings)
        self.email = email


# Notification templates mapping
NOTIFICATION_TEMPLATES: Dict[str, NotificationTemplateConfig] = {
    MessageMap.SYSTEM_TEST.value: NotificationTemplateConfig(
        push={
            "heading": template(
                "Test Push Notification for {{ name | default('User') }}"
            ),
            "body": template(
                "This is a test push notification message",
            ),
            "ios_sound": "default",
            "params": {
                "user_id": template("{{ user_id }}"),
                "url": template("{{ url }}"),
            },
        },
        inapp={
            "title": template("Test In-App Notification"),
            "message": template(
                "This is a test in-app notification for {{ name | default('User') }}",
            ),
            "icon": "test",
            "category": "test",
            "priority": "normal",
            "navigation": {
                "action": "SystemTest",
                "params": {
                    "user_id": template("{{ user_id }}"),
                },
            },
        },
    ),
    MessageMap.CUSTOM_NOTIFICATION.value: NotificationTemplateConfig(
        inapp={
            "title": template("{{ title | default('Custom Notification') }}"),
            "message": template(
                "{{ message | default('This is a custom notification') }}"
            ),
            "icon": "default",
            "category": "custom",
            "priority": "normal",
            "navigation": {
                "action": "CustomNotification",
                "params": {
                    "session_id": template("{{ session_id }}"),
                    "user_id": template("{{ user_id }}"),
                },
            },
        },
        push={
            "heading": template("{{ title | default('Custom Notification') }}"),
            "body": template(
                "{{ message | default('This is a custom notification') }}"
            ),
            "ios_sound": "default",
            "params": {
                "user_id": template("{{ user_id }}"),
                "url": template("{{ url }}"),
            },
        },
    ),
    MessageMap.POST_CALL_SUMMARY_COMPLETED.value: NotificationTemplateConfig(
        push={
            "heading": template("Post Call Summary Ready"),
            "body": template(
                "Your call notes with {{ hcp_name | default('the doctor') }} is now available.",
            ),
            "ios_sound": "default",
            "params": {
                "url": template("{{ url }}"),
                "session_id": template("{{ session_id }}"),
                "user_id": template("{{ user_id }}"),
            },
        },
        inapp={
            "title": template("Call Summary Ready"),
            "message": template(
                "Your call notes with {{ hcp_name | default('the doctor') }} is now available. Tap to view the summary.",
            ),
            "icon": "call_summary",
            "category": "session",
            "priority": "normal",
            "navigation": {
                "url": template("{{ url }}"),
                "action": "PostCallSummaryCompleted",
                "params": {
                    "session_id": template("{{ session_id }}"),
                    "user_id": template("{{ user_id }}"),
                },
            },
        },
    ),
    MessageMap.ALERT_NEW.value: NotificationTemplateConfig(
        push={
            "heading": template("New Alert"),
            # summary is pre-composed in Python (title + optional hcp_name) —
            # this engine only supports {{ var | default() }}, no {% if %}
            # blocks, so any title/hcp_name combining has to happen before
            # this template renders, not inside it.
            "body": template(
                "{{ summary | default('A new alert needs your review') }}"
            ),
            "ios_sound": "default",
            "params": {
                "url": template("{{ url }}"),
                "alert_id": template("{{ alert_id }}"),
                "user_id": template("{{ user_id }}"),
            },
        },
        inapp={
            "title": template("New Alert"),
            "message": template(
                "{{ summary | default('A new alert needs your review') }}. Tap to review."
            ),
            "icon": "alert",
            "category": "alert",
            "priority": "normal",
            "navigation": {
                "url": template("{{ url }}"),
                "action": "AlertNew",
                "params": {
                    "alert_id": template("{{ alert_id }}"),
                    "user_id": template("{{ user_id }}"),
                },
            },
        },
    ),
    # Alerts page tabs: "Alerts Received" is /alerts, "Insight Summary" is
    # /alerts?tab=insights (acme-harness-frontend AlertsView).
    MessageMap.ALERT_RECEIVED.value: NotificationTemplateConfig(
        push={
            "heading": template("New Alert"),
            "body": template(
                "{{ alert_title | default('You have a new alert') }}"
                " for {{ entity_name | default('one of your accounts') }}"
            ),
            "ios_sound": "default",
            "params": {
                "url": template("/alerts"),
                "user_id": template("{{ user_id }}"),
            },
        },
        inapp={
            "title": template("New Alert"),
            "message": template(
                "{{ alert_title | default('You have a new alert') }}"
                " for {{ entity_name | default('one of your accounts') }}."
                " Tap to review."
            ),
            "icon": "alert",
            "category": "alert",
            "priority": "normal",
            "navigation": {
                "url": template("/alerts"),
                "action": "AlertReceived",
                "params": {
                    "user_id": template("{{ user_id }}"),
                },
            },
        },
    ),
    MessageMap.INSIGHT_SUMMARY_NEW.value: NotificationTemplateConfig(
        push={
            "heading": template("New Insight Summary"),
            "body": template(
                "A new insight summary is ready for "
                "{{ entity_name | default('one of your accounts') }}"
            ),
            "ios_sound": "default",
            "params": {
                "url": template("/alerts?tab=insights"),
                "user_id": template("{{ user_id }}"),
            },
        },
        inapp={
            "title": template("New Insight Summary"),
            "message": template(
                "A new insight summary is ready for "
                "{{ entity_name | default('one of your accounts') }}. Tap to review."
            ),
            "icon": "alert",
            "category": "alert",
            "priority": "normal",
            "navigation": {
                "url": template("/alerts?tab=insights"),
                "action": "InsightSummaryNew",
                "params": {
                    "user_id": template("{{ user_id }}"),
                },
            },
        },
    ),
    MessageMap.PRECALL_VOICE_TRANSCRIPT_READY.value: NotificationTemplateConfig(
        inapp={
            "title": template("Pre-Call Transcript Ready"),
            "message": template(
                "Your pre-call voice transcript for {{ session_title | default('Pre-call transcript') }} is now available. Tap to review it.",
            ),
            "icon": "precall_transcript",
            "category": "session",
            "priority": "normal",
            "navigation": {
                "url": template("{{ url }}"),
                "action": "PrecallVoiceTranscriptReady",
                "params": {
                    "session_id": template("{{ session_id }}"),
                    "run_id": template("{{ run_id }}"),
                    "user_id": template("{{ user_id }}"),
                },
            },
        },
    ),
    MessageMap.USAGE_INACTIVE_2D.value: NotificationTemplateConfig(
        push={
            "heading": template("Jump back into Voice AI"),
            "body": template(
                "You have been away for a couple of days. Open Voice AI to pick up where you left off."
            ),
            "ios_sound": "default",
            "params": {
                "user_id": template("{{ user_id }}"),
            },
        },
        inapp={
            "title": template("Pick Up Where You Left Off"),
            "message": template(
                "It has been a couple of days since your last session. Jump back when you are ready for your next prep."
            ),
            "icon": "reminder",
            "category": "engagement",
            "priority": "normal",
            "navigation": {
                "action": "OpenHome",
                "params": {
                    "user_id": template("{{ user_id }}"),
                },
            },
        },
    ),
    MessageMap.REMINDER_MONDAY_PRECALL.value: NotificationTemplateConfig(
        push={
            "heading": template("Start the week with a plan"),
            "body": template(
                "Use Voice AI to prepare your pre-call briefs and talking points for the week ahead."
            ),
            "ios_sound": "default",
            "params": {
                "user_id": template("{{ user_id }}"),
            },
        },
        inapp={
            "title": template("Monday Pre-Call Reminder"),
            "message": template(
                "Take a few minutes to generate your pre-call prep in Voice AI before your week gets busy."
            ),
            "icon": "calendar",
            "category": "reminder",
            "priority": "normal",
            "navigation": {
                "action": "OpenHome",
                "params": {
                    "user_id": template("{{ user_id }}"),
                },
            },
        },
    ),
    MessageMap.REMINDER_FRIDAY_POSTCALL.value: NotificationTemplateConfig(
        push={
            "heading": template("Close out the week strong"),
            "body": template(
                "Before the week wraps up, log your post-call notes using Voice AI."
            ),
            "ios_sound": "default",
            "params": {
                "user_id": template("{{ user_id }}"),
            },
        },
        inapp={
            "title": template("Friday Post-Call Reminder"),
            "message": template(
                "Finish the week strong by capturing your post-call notes using Voice AI."
            ),
            "icon": "calendar",
            "category": "reminder",
            "priority": "normal",
            "navigation": {
                "action": "OpenHome",
                "params": {
                    "user_id": template("{{ user_id }}"),
                },
            },
        },
    ),
    # Roster lifecycle events (roster.access_granted / roster.access_revoked) are
    # email-only and fully tenant-owned — subject, body copy, and branding all
    # differ per tenant. They live in libs/tenant_configs/<tenant>/emails.py and
    # are resolved by get_notification_template() below.
}


def _get_tenant_email_template(message_type: str) -> Optional[Dict[str, Any]]:
    """Return the running tenant's email template dict for *message_type*, or None."""
    tenant_name = (get_settings().deployment.tenant_name or "").strip().lower()
    if not tenant_name:
        return None
    try:
        return (
            client_extensions(tenant_name)
            .get(NotificationChannels)
            .get_email_template(message_type)
        )
    except Exception:
        return None


def get_notification_template(
    message_type: str,
) -> Optional[NotificationTemplateConfig]:
    """
    Get notification template configuration for a message type.

    Looks in the shared NOTIFICATION_TEMPLATES first, then falls back to the
    running tenant's email templates for events that are tenant-owned.

    Args:
        message_type: MessageMap value

    Returns:
        NotificationTemplateConfig or None if not found
    """
    config = NOTIFICATION_TEMPLATES.get(message_type)
    if config is not None:
        return config

    email_template = _get_tenant_email_template(message_type)
    if email_template:
        return NotificationTemplateConfig(email=email_template)
    return None
