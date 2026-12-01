"""Feedback on messages and summaries: create, ownership check, list.

Copied from ``feedback/services/feedback_service.py``. Changes: repository
calls go through ``FeedbackRepository`` / ``SessionRepository`` in one
transaction each (module-level helpers keep the old imported names). Dropped:
the unused ``FEEDBACK_TABLE_NAME`` env read and the ``dynamodb_service`` /
``SyncSessionLocal`` imports kept only for old tests to patch.
"""

from datetime import datetime

from libs.data_models.feedback.feedback_models import Feedback, FeedbackRequest
from libs.logging.logging import get_logger

from control_plane.database.engine import async_transaction, transaction
from control_plane.features.conversations.repositories.feedback import (
    FeedbackRepository,
)
from control_plane.features.conversations.repositories.sessions import (
    SessionRepository,
)

logger = get_logger(__name__)


def create_feedback(**kwargs) -> dict:
    with transaction() as db:
        return FeedbackRepository(db).create_feedback(**kwargs)


def get_feedback_by_session(session_id: str) -> list[dict]:
    with transaction() as db:
        return FeedbackRepository(db).get_feedback_by_session(session_id)


async def get_by_session_id_async(session_id: str) -> dict | None:
    async with async_transaction() as db:
        return await SessionRepository(db).get_by_session_id_async(session_id)


class FeedbackService:
    @staticmethod
    async def create_feedback(
        feedback_request: FeedbackRequest, user_id: str
    ) -> Feedback:
        """
        Create a new feedback record.

        Strategy: Write to PostgreSQL first (primary), then DynamoDB (backup).
        PostgreSQL failure = request fails.
        DynamoDB failure = logged, but request succeeds.
        """
        current_time = int(datetime.now().timestamp() * 1000)

        # Determine whether to use message_id or message
        use_message_id = feedback_request.message_id is not None

        # Build Feedback object (generates UUID)
        feedback = Feedback(
            sentiment=feedback_request.sentiment,
            message_id=feedback_request.message_id if use_message_id else None,
            session_id=feedback_request.session_id,
            user_id=user_id,
            comment=feedback_request.comment,
            message=feedback_request.message if not use_message_id else None,
            created_at=current_time,
        )

        # 1. PRIMARY WRITE: PostgreSQL (must succeed)
        try:
            create_feedback(
                feedback_id=feedback.id,
                session_id=feedback.session_id,
                user_id=feedback.user_id,
                sentiment=feedback.sentiment,
                created_at_ms=feedback.created_at,
                message_id=feedback.message_id,
                comment=feedback.comment,
                message=feedback.message,
            )
            logger.debug(f"Created feedback {feedback.id} in PostgreSQL")
        except Exception as e:
            logger.error(f"PostgreSQL write failed for feedback {feedback.id}: {e}")
            raise  # Fail the request if PostgreSQL write fails

        return feedback

    @staticmethod
    async def verify_session_ownership(session_id: str, user_id: str) -> bool:
        """Verify that the session belongs to the authenticated user (read from PG)."""
        try:
            session_data = await get_by_session_id_async(session_id)
            if not session_data:
                return False
            return session_data.get("userId") == user_id
        except Exception as e:
            logger.error(f"Error verifying session ownership: {e}")
            return False

    @staticmethod
    async def get_feedback_by_session(session_id: str, user_id: str) -> list[Feedback]:
        """
        Get all feedback for a session (if user owns the session).

        Reads from PostgreSQL only.
        """
        # Verify session ownership first (reads from PostgreSQL)
        if not await FeedbackService.verify_session_ownership(session_id, user_id):
            return []

        try:
            # READ FROM POSTGRESQL ONLY
            feedback_items = get_feedback_by_session(session_id)
            return [Feedback(**item) for item in feedback_items]
        except Exception as e:
            logger.error(f"Error getting feedback for session {session_id}: {e}")
            return []
