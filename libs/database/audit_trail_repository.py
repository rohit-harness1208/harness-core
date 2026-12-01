"""
Fire-and-forget audit logging against the shared, feature-agnostic
user_management_audit_trail table.

Errors in audit logging never break the caller's main operation. Lives here
(not in a feature module) because it's written to by more than one feature
(admin user-management, alerts decisions) — cross-cutting code belongs under
libs/, not inside any one feature package.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from libs.database.sync_models import UserManagementAuditTrail
from libs.database.sync_session import SyncSessionLocal
from libs.logging.logging import get_logger

logger = get_logger(__name__)


def build_audit_record(
    tenant_id: str | uuid.UUID,
    event_type: str,
    action: str,
    actor_user_id: str,
    actor_role: str,
    status: str = "SUCCESS",
    target_user_id: Optional[str] = None,
    details: Optional[dict[str, Any]] = None,
    error_message: Optional[str] = None,
    actor_ip: Optional[str] = None,
) -> UserManagementAuditTrail:
    """An unsaved audit row. For callers that must write the audit entry in
    the same transaction as the change it records (feature access), rather
    than fire-and-forget via :func:`log_audit_event`."""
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


def log_audit_event(
    tenant_id: str,
    event_type: str,
    action: str,
    actor_user_id: str,
    actor_role: str,
    status: str = "SUCCESS",
    target_user_id: Optional[str] = None,
    details: Optional[dict[str, Any]] = None,
    error_message: Optional[str] = None,
    actor_ip: Optional[str] = None,
) -> bool:
    """
    Write a single audit record to user_management_audit_trail.

    Returns True on success, False on failure (never raises).
    """
    session = SyncSessionLocal()
    try:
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
        session.add(record)
        session.commit()
        return True
    except Exception:
        session.rollback()
        logger.error(
            "Failed to write audit event %s for actor=%s target=%s",
            event_type,
            actor_user_id,
            target_user_id,
            exc_info=True,
        )
        return False
    finally:
        session.close()
