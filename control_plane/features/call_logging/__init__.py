"""Post-call submission to the client's CRM, CRM forms and call records.

The public surface: ``CallLogging`` (what other features call), the events, the
CRM audit storage scope, the CRM Overview and partner CRM-read constants and
errors their routes use, and
what the CRM routes need — ``resolve_crm`` and its errors, the form helpers
(``CrmForm``), the CRM Slack notice types, and the hand-run Crm mapping
builder (``CrmMappingBuilder``, run by ``scripts/build_crm_mappings.py``). Only classes and functions are
exported, never module objects.
"""

from control_plane.features.call_logging.domain.audit_storage import CRM_AUDIT_SCOPE
from control_plane.features.call_logging.domain.events import PostCallSubmitted
from control_plane.features.call_logging.domain.models.call_log import (
    CallLogEntry,
    CrmCallStatus,
)
from control_plane.features.call_logging.repositories.crm_overview import (
    SESSION_STATUS_FILTERS,
    STUCK_WINDOW_NOTE,
    USER_SORT_ORDER_BY,
)
from control_plane.features.call_logging.services.call_logging import CallLogging
from control_plane.features.call_logging.services.crm_form import CrmForm
from control_plane.features.call_logging.services.crm_notifier import (
    CrmEvent,
    Severity,
    safe_notify,
)
from control_plane.features.call_logging.services.factory import (
    UnknownProvider,
    build_notifier,
    resolve_crm,
)
from control_plane.features.call_logging.services.mapping_builder import (
    CrmMappingBuilder,
)
from control_plane.features.call_logging.services.partner_calls import (
    DEFAULT_LIMIT,
    DEFAULT_PAGE,
    MAX_LIMIT,
    InvalidEmailError,
    RepNotFoundError,
    UnknownCrmError,
)
from control_plane.features.call_logging.services.read_ops import GetCrmOptions

__all__ = [
    "CallLogEntry",
    "CRM_AUDIT_SCOPE",
    "DEFAULT_LIMIT",
    "DEFAULT_PAGE",
    "MAX_LIMIT",
    "SESSION_STATUS_FILTERS",
    "STUCK_WINDOW_NOTE",
    "USER_SORT_ORDER_BY",
    "CallLogging",
    "CrmCallStatus",
    "CrmEvent",
    "CrmForm",
    "GetCrmOptions",
    "InvalidEmailError",
    "PostCallSubmitted",
    "RepNotFoundError",
    "Severity",
    "UnknownCrmError",
    "UnknownProvider",
    "CrmMappingBuilder",
    "build_notifier",
    "resolve_crm",
    "safe_notify",
]
