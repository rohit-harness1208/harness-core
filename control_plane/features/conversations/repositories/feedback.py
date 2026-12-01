"""Read and write ``feedbacks`` rows (PostgreSQL).

Copied from ``libs/database/feedback_repository.py``. Each method gives the same
answer as the old function of the same name (dicts matching the Pydantic
``Feedback`` aliases).

Changes: functions became methods of ``FeedbackRepository``, which is given
the caller's ``Session``. The insert runs in a savepoint and never commits; the
caller's ``transaction()`` commits (the row is flushed and refreshed inside the
savepoint, as the old commit+refresh did). The model comes from
``control_plane.database.models.conversations``.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from libs.logging.logging import get_logger
from sqlalchemy import select
from sqlalchemy.orm import Session

from control_plane.database.models.conversations import Feedback

logger = get_logger(__name__)


def _parse_uuid(s: str) -> uuid.UUID:
    """Parse string to UUID. Raises ValueError if invalid."""
    return uuid.UUID(s)


class FeedbackRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def create_feedback(
        self,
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
        session = self._session
        try:
            with session.begin_nested():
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
                session.flush()
                session.refresh(feedback)

            return _feedback_to_dict(feedback)
        except Exception as e:
            logger.error(f"Error creating feedback in PostgreSQL: {e}")
            raise

    def get_feedback_by_session(self, session_id: str) -> list[dict[str, Any]]:
        """
        Get all feedback for a session from PostgreSQL.

        Returns list of dicts matching Pydantic Feedback model structure.
        """
        q = select(Feedback).where(Feedback.session_id == session_id)
        result = self._session.execute(q)
        feedbacks = result.scalars().all()
        return [_feedback_to_dict(f) for f in feedbacks]

    def get_feedback_by_id(self, feedback_id: str) -> dict[str, Any] | None:
        """Get single feedback by ID (UUID string)."""
        try:
            feedback_uuid = _parse_uuid(feedback_id)
            q = select(Feedback).where(Feedback.id == feedback_uuid)
            result = self._session.execute(q)
            feedback = result.scalar_one_or_none()
            return _feedback_to_dict(feedback) if feedback else None
        except ValueError:
            logger.warning(f"Invalid UUID format: {feedback_id}")
            return None

    def list_feedbacks_created_in_range(
        self,
        since_ms: int,
        until_ms: int,
    ) -> list[dict[str, Any]]:
        """List feedbacks with created_at_ms in [since_ms, until_ms]. For analytics."""
        q = (
            select(Feedback)
            .where(
                Feedback.created_at_ms >= since_ms,
                Feedback.created_at_ms <= until_ms,
            )
            .order_by(Feedback.created_at_ms.asc())
        )
        result = self._session.execute(q)
        rows = result.scalars().all()
        return [_feedback_to_dict(f) for f in rows]

    def list_all_feedbacks(self, limit: int = 50000) -> list[dict[str, Any]]:
        """List feedbacks for analytics, ordered by created_at_ms desc. Limited by limit."""
        q = (
            select(Feedback)
            .order_by(Feedback.created_at_ms.desc().nulls_last())
            .limit(limit)
        )
        result = self._session.execute(q)
        rows = result.scalars().all()
        return [_feedback_to_dict(f) for f in rows]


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
