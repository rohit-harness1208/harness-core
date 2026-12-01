"""Tenant-agnostic CRM outcome notifications (see ``CrmNotifier``).

Allowed dependencies: ``libs.logging``, ``libs.sentry``, ``httpx``. Never import
tenant configs, CRM-vendor code, ``integrations.*``, ``libs.notifications`` or
``libs.email`` here — tenant/CRM names arrive only as ``CrmEvent`` field values.

Copied from ``libs/crm_notifier/__init__.py``. Changes: imports point at this
feature's copies (and connectors' recorded copies); nothing else changed.
"""

from control_plane.features.call_logging.services.crm_notifier.base import (
    DEFAULT_TIMEOUT_S,
    CrmNotifier,
    NullNotifier,
    safe_notify,
)
from control_plane.features.call_logging.services.crm_notifier.event import (
    CrmEvent,
    Severity,
)
from control_plane.features.call_logging.services.crm_notifier.slack import (
    SlackNotifier,
    is_usable_webhook_url,
)

__all__ = [
    "DEFAULT_TIMEOUT_S",
    "CrmEvent",
    "CrmNotifier",
    "NullNotifier",
    "Severity",
    "SlackNotifier",
    "is_usable_webhook_url",
    "safe_notify",
]
