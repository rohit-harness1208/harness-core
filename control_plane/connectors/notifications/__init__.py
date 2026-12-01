"""Notification delivery plugs: SNS push, SES email, Slack webhook.

Each channel has one vendor today, so there is no shared base class or
registry entry; add them when a channel gains a second vendor.
"""

from control_plane.connectors.notifications.ses_email import SesEmailSender
from control_plane.connectors.notifications.slack import SlackWebhook
from control_plane.connectors.notifications.sns_push import PushResult, SnsPushSender

__all__ = ["PushResult", "SesEmailSender", "SlackWebhook", "SnsPushSender"]
