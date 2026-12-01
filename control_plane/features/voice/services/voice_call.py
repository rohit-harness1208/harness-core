"""Store a voice call's id on its session.

Copied from ``workflow/services/voice_call_service.py``. Changes: "Session not
found" is ``WorkflowRequestError`` (the route answers with the same 404); the
session is written through ``Conversations``. Moved here from the
orchestration feature.
"""

from datetime import datetime, timezone

from libs.data_models.voice_calls.voice_calls import (
    CallIdRequest,
    CallIdResponse,
)
from libs.logging.logging import get_logger

from control_plane.features.conversations import WorkflowRequestError

logger = get_logger(__name__)


def _conversations():
    from control_plane.features.conversations import Conversations

    return Conversations()


async def store_call_id_async(session_id: str, user_id: str, call_id: str) -> bool:
    return await _conversations().store_call_id(session_id, user_id, call_id)


async def upsert_from_item_async(item: dict) -> bool:
    return await _conversations().upsert_session(item)


class VoiceCallService:
    @staticmethod
    async def store_call_id(request: CallIdRequest, user_id: str) -> CallIdResponse:
        """Store the call ID after an ownership-checked Postgres write succeeds."""
        try:
            stored = await store_call_id_async(
                request.session_id, user_id, request.call_id
            )
            if not stored:
                raise WorkflowRequestError(
                    status_code=404,
                    detail="Session not found",
                )

            logger.debug("Updated call_id")

            return CallIdResponse(
                status="success",
                message="Call ID stored successfully",
                result={"session_id": request.session_id, "call_id": request.call_id},
            )

        except WorkflowRequestError:
            raise
        except Exception as e:
            logger.error(f"Failed to update call ID: {str(e)}")
            raise

    @staticmethod
    async def _create_session_record(session_id: str, session_type: str, user_id: str):
        """Create a session record. Write to Postgres only (DynamoDB write commented out)."""
        try:
            current_time = int(datetime.now(timezone.utc).timestamp() * 1000)
            item = {
                "sessionId": session_id,
                "userId": user_id,
                "sessionType": session_type,
                "originalSessionType": session_type,
                "callId": None,
                "messageCount": 0,
                "conversationTurns": 0,
                "firstQuery": f"{session_type.title()} session",
                "updatedAt": current_time,
                "createdAt": current_time,
            }
            # session_table.put_item(Item=item)

            try:
                await upsert_from_item_async(item)
            except Exception as pg_err:
                logger.warning("PG session upsert failed: %s", pg_err)

            logger.debug(
                f"Created {session_type} session record for session {session_id}"
            )
        except Exception as e:
            logger.error(f"Failed to create session record: {str(e)}")
            raise
