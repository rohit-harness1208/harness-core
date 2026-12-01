"""``/session`` and ``/v2/session``: the signed-in user's sessions.

Copied from ``session.routes.session`` and ``session.routes.session_v2``. Same
paths, methods, status codes and bodies. Changes: ``CurrentUser`` (behind the
``protected`` group) instead of ``get_required_user``; the work goes through
``Conversations`` (``get_conversations``); ``TENANT_NAME`` comes from Settings;
a search error the service raises as ``SessionSearchError`` becomes the same
``HTTPException`` here.

- ``sessions_router``: ``/session`` (old ``session.routes.session``).
- ``sessions_v2_router``: ``/v2/session`` (old ``session.routes.session_v2``).
"""

from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from libs.data_models.session.session_models import (
    PostCallSessionListResponse,
    SessionListResponse,
    SessionListResponseV2,
)
from libs.data_models.workflow.workflow_models import WorkflowResponse
from libs.database.user_repository import get_auth_broker_sub_by_provider_user_id
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_conversations
from control_plane.api.schemas.sessions import UpdateConversationSummaryRequest
from control_plane.auth.dependencies import CurrentTenant, CurrentUser
from control_plane.features.conversations import (
    Conversations,
    SessionNotFoundError,
    SessionSearchError,
)

logger = get_logger(__name__)

sessions_router = APIRouter(prefix="/session", tags=["session"])
sessions_v2_router = APIRouter(prefix="/v2/session", tags=["session"])

ConversationsDep = Annotated[Conversations, Depends(get_conversations)]


@sessions_router.get("/", response_model=SessionListResponse)
async def get_all_sessions(
    user: CurrentUser, tenant: CurrentTenant, conversations: ConversationsDep
):
    """Get all sessions for the authenticated user."""
    try:
        result = await conversations.list_sessions(
            user_id=user.sub or user.id, tenant_id=tenant.data_tenant
        )
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get sessions: {str(e)}")


@sessions_router.get("/search")
async def search_sessions(
    user: CurrentUser,
    tenant: CurrentTenant,
    conversations: ConversationsDep,
    query: Optional[str] = Query(
        None,
        description="Search query for session titles, content, summaries, HCPs, and documents",
    ),
    session_types: Optional[str] = Query(
        None,
        description="Filter by session types (comma-separated: text,voice,post_call)",
    ),
    date_from: Optional[str] = Query(
        None, description="Filter sessions created after this date (ISO format)"
    ),
    date_to: Optional[str] = Query(
        None, description="Filter sessions created before this date (ISO format)"
    ),
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    page_size: int = Query(
        20, ge=1, le=100, description="Number of results per page (max 100)"
    ),
):
    """
    Search sessions with advanced filtering and pagination.

    Features:
    - Full-text search across session titles, conversation content, summaries, HCP names, and document names
    - Filter by session types (text, voice, post_call)
    - Filter by date range (session creation date)
    - Pagination support
    - Search result highlighting
    - User-scoped search (security)

    Example queries:
    - "Dr. Smith" - Find sessions mentioning Dr. Smith
    - "lupus nephritis" - Find sessions discussing lupus nephritis
    """

    try:
        # Parse comma-separated session_types into a list
        parsed_session_types = None
        if session_types:
            parsed_session_types = [
                s.strip() for s in session_types.split(",") if s.strip()
            ]

        # Use provider_user_id for tam_user_id filtering
        tam_user_id = getattr(user, "provider_user_id", None) or user.sub
        # The deployment's data tenant.
        tenant_name = tenant.data_tenant
        result = await conversations.search_sessions(
            tam_user_id=tam_user_id,
            query=query or "",
            session_types=parsed_session_types,
            date_from=date_from,
            date_to=date_to,
            page=page,
            page_size=page_size,
            user_id=user.sub or user.id,
            tenant_name=tenant_name,
        )

        return result

    except SessionSearchError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@sessions_router.get("/post-call", response_model=PostCallSessionListResponse)
async def get_post_call_sessions(
    user: CurrentUser,
    conversations: ConversationsDep,
    provider_user_id: str | None = Query(default=None),
):
    """Get all post_call sessions for the authenticated user — or, for an
    admin, the rep they've selected (``?provider_user_id=<rep>``), so an
    HQ/admin viewing the calendar sees the SELECTED rep's sessions instead of
    always falling back to their own. Non-admins always get their own,
    regardless of what's passed.

    When an admin successfully resolves a target rep, the admin's OWN
    sessions started on behalf of THAT SAME rep (``Session.user_id`` is the
    admin's own sub, ``Session.provider_user_id`` matches the selected rep)
    are UNIONed in alongside the resolved rep's sessions, deduped — see
    ``SessionService.get_post_call_sessions``. Sessions the admin started for
    a DIFFERENT rep are filtered out so selecting rep A never shows a call
    logged on behalf of rep B.

    If the target rep can't be resolved (e.g. never logged in themselves —
    there is no separate rep identity to union in), the admin's own sessions
    are still filtered down to just the ones logged for THIS rep, rather than
    falling back to the admin's entire, unfiltered call history.
    """
    try:
        self_id = user.sub or user.id
        target_id = self_id
        extra_id = None
        target_provider_filter = None
        is_admin = "admin" in (user.role or "").lower()
        if is_admin and provider_user_id:
            resolved_id = await get_auth_broker_sub_by_provider_user_id(
                provider_user_id
            )
            if resolved_id:
                target_id = resolved_id
                extra_id = self_id
            else:
                target_id = self_id
                target_provider_filter = provider_user_id
        result = await conversations.list_post_call_sessions(
            user_id=target_id,
            extra_user_id=extra_id,
            extra_user_provider_filter=provider_user_id if extra_id else None,
            target_provider_filter=target_provider_filter,
        )
        return result

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to get post_call sessions: {str(e)}"
        )


@sessions_router.get("/{session_id}", response_model=WorkflowResponse)
async def get_session(
    session_id: str, user: CurrentUser, conversations: ConversationsDep
):
    """Get session data with all runs by session ID."""
    try:
        result = await conversations.get_session(session_id=session_id, user=user)

        return result

    except SessionNotFoundError as e:
        # Do not disclose whether an unavailable session was soft-deleted.
        raise HTTPException(
            status_code=404, detail=f"Session {session_id} not found"
        ) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get session: {str(e)}")


@sessions_router.patch("/{session_id}/conversation-summary")
async def update_conversation_summary(
    session_id: str,
    body: UpdateConversationSummaryRequest,
    user: CurrentUser,
    conversations: ConversationsDep,
):
    """Update the conversation summary for a session."""
    try:
        """
        # if os.getenv("ENVIRONMENT") == "prod" and user.role != "user":
        #     raise HTTPException(
        #         status_code=403,
        #         detail="Only users with role 'user' can update the conversation summary",
        #     )
        """

        result = await conversations.update_summary(
            session_id=session_id,
            user_id=user.sub or user.id,
            conversation_summary=body.conversation_summary,
            hcp=body.hcp,
            account=body.account,
        )
        return result

    except Exception as e:
        error_message = str(e)
        if "not found" in error_message.lower():
            raise HTTPException(status_code=404, detail=error_message)
        elif "access denied" in error_message.lower():
            raise HTTPException(status_code=403, detail=error_message)
        elif "deleted" in error_message.lower():
            raise HTTPException(status_code=410, detail=error_message)
        elif "can no longer be edited" in error_message.lower():
            raise HTTPException(status_code=409, detail=error_message)
        else:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to update conversation summary: {error_message}",
            )


@sessions_router.delete("/{session_id}")
async def delete_session(
    session_id: str, user: CurrentUser, conversations: ConversationsDep
):
    """Soft delete a session by session ID."""
    try:
        result = await conversations.delete_session(
            session_id=session_id, user_id=user.sub or user.id
        )

        return result

    except Exception as e:
        # Handle specific error cases with appropriate HTTP status codes
        error_message = str(e)

        if "not found" in error_message.lower():
            raise HTTPException(status_code=404, detail=error_message)
        elif "access denied" in error_message.lower():
            raise HTTPException(status_code=403, detail=error_message)
        elif "already deleted" in error_message.lower():
            raise HTTPException(status_code=409, detail=error_message)
        else:
            raise HTTPException(
                status_code=500, detail=f"Failed to delete session: {error_message}"
            )


@sessions_router.get("/{session_id}/run/{run_id}/status")
async def get_run_status(
    session_id: str,
    run_id: str,
    user: CurrentUser,
    conversations: ConversationsDep,
):
    """Get the status of a specific run."""
    try:
        result = await conversations.get_run_status(
            session_id=session_id, user_id=user.sub or user.id, run_id=run_id
        )

        return result

    except Exception as e:
        error_message = str(e)

        if "not found" in error_message.lower():
            raise HTTPException(status_code=404, detail=error_message)
        elif "access denied" in error_message.lower():
            raise HTTPException(status_code=403, detail=error_message)
        else:
            raise HTTPException(
                status_code=500, detail=f"Failed to get run status: {error_message}"
            )


@sessions_router.get("/{session_id}/presigned-url/{document_id}")
async def get_presigned_url(
    session_id: str,
    document_id: str,
    user: CurrentUser,
    conversations: ConversationsDep,
):
    """Generate a presigned URL for the given document path"""
    try:
        presigned_url = await conversations.document_download_link(
            session_id, document_id
        )
    except Exception as e:
        logger.error(
            "Error generating presigned URL for document_id '%s': %s",
            document_id,
            e,
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail="Internal server error")

    if presigned_url:
        return {"presigned_url": presigned_url, "document_id": document_id}

    raise HTTPException(
        status_code=404,
        detail="PDF not available for this document. It may not have been indexed yet.",
    )


@sessions_v2_router.get("/", response_model=SessionListResponseV2)
async def get_all_sessions_v2(
    user: CurrentUser,
    tenant: CurrentTenant,
    conversations: ConversationsDep,
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    page_size: int = Query(
        20, ge=1, le=100, description="Number of results per page (max 100)"
    ),
):
    """The v1 session list plus pin state and extracted HCP/HCO accounts,
    paginated. Pinned sessions come first, each group newest first."""
    try:
        return await conversations.list_sessions_v2(
            user_id=user.sub or user.id,
            tenant_id=tenant.data_tenant,
            page=page,
            page_size=page_size,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get sessions: {str(e)}")


@sessions_v2_router.put("/{session_id}/pin")
async def pin_session(
    session_id: str, user: CurrentUser, conversations: ConversationsDep
):
    """Pin a session to the top of the list."""
    return await _set_pin(conversations, session_id, user, True)


@sessions_v2_router.delete("/{session_id}/pin")
async def unpin_session(
    session_id: str, user: CurrentUser, conversations: ConversationsDep
):
    """Unpin a session."""
    return await _set_pin(conversations, session_id, user, False)


async def _set_pin(
    conversations: Conversations, session_id: str, user, pinned: bool
) -> dict:
    try:
        found = await conversations.set_pin(session_id, user.sub or user.id, pinned)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update pin: {str(e)}")
    if not found:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "pin_flag": pinned}


__all__ = ["sessions_router", "sessions_v2_router"]
