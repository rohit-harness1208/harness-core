"""``/feedback``: feedback on messages and summaries.

Copied from ``feedback.routes.feedback``. Same paths, methods, status codes and
bodies. Changes: ``CurrentUser`` (behind the ``protected`` group) instead of
``get_required_user``; the work goes through ``Conversations``
(``get_conversations``).
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from libs.data_models.feedback.feedback_models import FeedbackRequest, FeedbackResponse

from control_plane.api.dependencies import get_conversations
from control_plane.auth.dependencies import CurrentUser
from control_plane.features.conversations import Conversations

feedback_router = APIRouter(prefix="/feedback", tags=["feedback"])

ConversationsDep = Annotated[Conversations, Depends(get_conversations)]


@feedback_router.post("/", response_model=FeedbackResponse)
async def create_feedback(
    feedback_request: FeedbackRequest,
    user: CurrentUser,
    conversations: ConversationsDep,
) -> FeedbackResponse:
    """Create feedback for a message"""
    try:
        # Validate that either message_id or message is provided (but not neither)
        if not feedback_request.message_id and not feedback_request.message:
            raise HTTPException(
                status_code=400, detail="Either message_id or message must be provided"
            )

        # Verify the session belongs to the authenticated user
        user_id = user.sub or user.id
        if not await conversations.owns_session(feedback_request.session_id, user_id):
            raise HTTPException(status_code=404, detail="Session not found")

        # Create feedback record.
        feedback = await conversations.add_feedback(feedback_request, user_id)

        return FeedbackResponse(
            id=feedback.id,
            sentiment=feedback.sentiment,
            message_id=feedback.message_id,
            session_id=feedback.session_id,
            user_id=feedback.user_id,
            comment=feedback.comment,
            message=feedback.message,
            created_at=feedback.created_at,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error creating feedback: {str(e)}"
        )


@feedback_router.get("/feedback/session/{session_id}")
async def get_session_feedback(
    session_id: str, user: CurrentUser, conversations: ConversationsDep
):
    """Get all feedback for a session"""
    try:
        user_id = user.sub or user.id
        feedback_list = await conversations.list_feedback(session_id, user_id)

        return {
            "session_id": session_id,
            "feedback": [
                FeedbackResponse(
                    id=feedback.id,
                    sentiment=feedback.sentiment,
                    message_id=feedback.message_id,
                    session_id=feedback.session_id,
                    user_id=feedback.user_id,
                    comment=feedback.comment,
                    message=feedback.message,
                    created_at=feedback.created_at,
                )
                for feedback in feedback_list
            ],
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error getting session feedback: {str(e)}"
        )
