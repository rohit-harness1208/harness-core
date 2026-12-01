"""
Feedback repository: CRUD operations for PostgreSQL feedbacks table.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from sqlalchemy import select

from libs.database.sync_models import Feedback
from libs.database.sync_session import SyncSessionLocal
from libs.logging.logging import get_logger

logger = get_logger(__name__)


def _parse_uuid(s: str) -> uuid.UUID:
    """Parse string to UUID. Raises ValueError if invalid."""
    return uuid.UUID(s)


def create_feedback(
    feedback_id: str,
    session_id: str,
    user_id: str,
    sentiment: str,
    created_at_ms: int,
    message_id: Optional[str] = None,
    comment: Optional[str] = None,
    message: Optional[str] = None,
) -> dict[str, Any]:
    """
    Create feedback in PostgreSQL.

    Args:
        feedback_id: UUID string from Pydantic model (will be converted to UUID).

    Returns dict matching Pydantic Feedback model structure.
    """
    session = SyncSessionLocal()
    try:
        feedback = Feedback(
            id=_parse_uuid(feedback_id),
            session_id=session_id,
            user_id=user_id,
            sentiment=sentiment,
            created_at_ms=created_at_ms,
            message_id=message_id,
            comment=comment,
            message=message,
        )
        session.add(feedback)
        session.commit()
        session.refresh(feedback)

        return _feedback_to_dict(feedback)
    except Exception as e:
        session.rollback()
        logger.error(f"Error creating feedback in PostgreSQL: {e}")
        raise
    finally:
        session.close()


def get_feedback_by_session(session_id: str) -> list[dict[str, Any]]:
    """
    Get all feedback for a session from PostgreSQL.

    Returns list of dicts matching Pydantic Feedback model structure.
    """
    session = SyncSessionLocal()
    try:
        q = select(Feedback).where(Feedback.session_id == session_id)
        result = session.execute(q)
        feedbacks = result.scalars().all()
        return [_feedback_to_dict(f) for f in feedbacks]
    finally:
        session.close()


def get_feedback_by_id(feedback_id: str) -> dict[str, Any] | None:
    """Get single feedback by ID (UUID string)."""
    session = SyncSessionLocal()
    try:
        feedback_uuid = _parse_uuid(feedback_id)
        q = select(Feedback).where(Feedback.id == feedback_uuid)
        result = session.execute(q)
        feedback = result.scalar_one_or_none()
        return _feedback_to_dict(feedback) if feedback else None
    except ValueError:
        logger.warning(f"Invalid UUID format: {feedback_id}")
        return None
    finally:
        session.close()


def list_feedbacks_created_in_range(
    since_ms: int,
    until_ms: int,
) -> list[dict[str, Any]]:
    """List feedbacks with created_at_ms in [since_ms, until_ms]. For analytics."""
    session = SyncSessionLocal()
    try:
        q = (
            select(Feedback)
            .where(
                Feedback.created_at_ms >= since_ms,
                Feedback.created_at_ms <= until_ms,
            )
            .order_by(Feedback.created_at_ms.asc())
        )
        result = session.execute(q)
        rows = result.scalars().all()
        return [_feedback_to_dict(f) for f in rows]
    finally:
        session.close()


def list_all_feedbacks(limit: int = 50000) -> list[dict[str, Any]]:
    """List feedbacks for analytics, ordered by created_at_ms desc. Limited by limit."""
    session = SyncSessionLocal()
    try:
        q = (
            select(Feedback)
            .order_by(Feedback.created_at_ms.desc().nulls_last())
            .limit(limit)
        )
        result = session.execute(q)
        rows = result.scalars().all()
        return [_feedback_to_dict(f) for f in rows]
    finally:
        session.close()


def _feedback_to_dict(feedback: Feedback) -> dict[str, Any]:
    """Convert Feedback model to dict matching Pydantic model aliases."""
    return {
        "id": str(feedback.id),
        "sessionId": feedback.session_id,
        "userId": feedback.user_id,
        "messageId": feedback.message_id,
        "sentiment": feedback.sentiment,
        "comment": feedback.comment,
        "message": feedback.message,
        "createdAt": feedback.created_at_ms,
    }
