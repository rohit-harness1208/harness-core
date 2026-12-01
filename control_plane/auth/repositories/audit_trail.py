"""Audit rows in the shared ``user_management_audit_trail`` table.

Copied from ``libs.database.audit_trail_repository``. ``log_event`` is written
in the caller's transaction, inside a savepoint: an error rolls back only the
audit row, is logged, and returns ``False`` (it never raises, as before). The
row is stored when the caller's transaction commits.
"""

from __future__ import annotations

import uuid
from typing import Any

from libs.logging.logging import get_logger
from sqlalchemy.orm import Session

from control_plane.database.models.auth import UserManagementAuditTrail

logger = get_logger(__name__)


def build_audit_record(
    tenant_id: str | uuid.UUID,
    event_type: str,
    action: str,
    actor_user_id: str,
    actor_role: str,
    status: str = "SUCCESS",
    target_user_id: str | None = None,
    details: dict[str, Any] | None = None,
    error_message: str | None = None,
    actor_ip: str | None = None,
) -> UserManagementAuditTrail:
    """An unsaved audit row. For callers that must write the audit entry in
    the same transaction as the change it records (feature access), rather
    than fire-and-forget via :meth:`AuditTrailRepository.log_event`."""
    return UserManagementAuditTrail(
        tenant_id=tenant_id
        if isinstance(tenant_id, uuid.UUID)
        else uuid.UUID(tenant_id),
        event_type=event_type,
        action=action,
        actor_user_id=actor_user_id,
        actor_role=actor_role,
        target_user_id=uuid.UUID(target_user_id) if target_user_id else None,
        status=status,
        details=details,
        error_message=error_message,
        actor_ip=actor_ip,
    )


class AuditTrailRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def log_event(
        self,
        tenant_id: str,
        event_type: str,
        action: str,
        actor_user_id: str,
        actor_role: str,
        status: str = "SUCCESS",
        target_user_id: str | None = None,
        details: dict[str, Any] | None = None,
        error_message: str | None = None,
        actor_ip: str | None = None,
    ) -> bool:
        """
        Add a single audit record to user_management_audit_trail.

        Returns True on success, False on failure (never raises).
        """
        try:
            with self._session.begin_nested():
                record = build_audit_record(
                    tenant_id=tenant_id,
                    event_type=event_type,
                    action=action,
                    actor_user_id=actor_user_id,
                    actor_role=actor_role,
                    target_user_id=target_user_id,
                    status=status,
                    details=details,
                    error_message=error_message,
                    actor_ip=actor_ip,
                )
                self._session.add(record)
            return True
        except Exception:
            logger.error(
                "Failed to write audit event %s for actor=%s target=%s",
                event_type,
                actor_user_id,
                target_user_id,
                exc_info=True,
            )
            return False
