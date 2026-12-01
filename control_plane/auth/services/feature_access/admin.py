"""Feature access admin service: the one object the admin routes use.

Composed from the per-resource services (``feature_service``,
``group_service``, ``audit_service``, ``support_service``); shared helpers in
``common``. All SQL lives in ``control_plane.auth.repositories.feature_access``, all
decision logic in ``control_plane.auth.domain.feature_access.evaluator`` / ``rules``.

Copied from ``feature_access/services/feature_access_service.py``.
"""

from control_plane.auth.services.feature_access.audit import AuditService
from control_plane.auth.services.feature_access.common import Actor
from control_plane.auth.services.feature_access.features import FeatureService
from control_plane.auth.services.feature_access.groups import GroupService
from control_plane.auth.services.feature_access.support import SupportService

__all__ = ["Actor", "FeatureAccessAdminService"]


class FeatureAccessAdminService(
    FeatureService, GroupService, AuditService, SupportService
):
    pass
