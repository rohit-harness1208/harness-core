"""``Conversations``: what the rest of Harness may ask this feature to do.

Each method hands off to the copied service with the same arguments, so the
answers and errors are the old ones. Methods other features need (session and
run reads/writes for orchestration, voice, call logging) are added in their
phases.
"""

from __future__ import annotations

from typing import Any, List, Optional

from libs.data_models.feedback.feedback_models import Feedback, FeedbackRequest
from libs.data_models.session.session_models import (
    PostCallSessionListResponse,
    SessionListResponse,
    SessionListResponseV2,
)
from libs.data_models.workflow.workflow_models import WorkflowResponse

from control_plane.auth import User
from control_plane.database.engine import async_transaction, transaction
from control_plane.features.conversations.repositories.feedback import (
    FeedbackRepository,
)
from control_plane.features.conversations.repositories.runs import RunRepository
from control_plane.features.conversations.repositories.session_extracts import (
    SessionExtractsRepository,
)
from control_plane.features.conversations.repositories.sessions import (
    SessionRepository,
)
from control_plane.features.conversations.services.feedback import FeedbackService
from control_plane.features.conversations.services.preferences import (
    UserPreferencesService,
)
from control_plane.features.conversations.services.session_search import (
    SessionSearchService,
)
from control_plane.features.conversations.services.session_update import (
    SessionUpdateService,
    session_repo_set_submission_status_async,
)
from control_plane.features.conversations.services.sessions import (
    SessionService,
    session_repo_get_async,
)


class Conversations:
    def __init__(self, preferences: UserPreferencesService | None = None) -> None:
        self._preferences = preferences or UserPreferencesService()

    # ---------- sessions ----------

    async def list_sessions(
        self, user_id: str, tenant_id: Optional[str] = None
    ) -> SessionListResponse:
        return await SessionService.get_all_sessions(
            user_id=user_id, tenant_id=tenant_id
        )

    async def list_sessions_v2(
        self,
        user_id: str,
        tenant_id: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> SessionListResponseV2:
        return await SessionService.get_all_sessions_v2(
            user_id=user_id, tenant_id=tenant_id, page=page, page_size=page_size
        )

    async def search_sessions(self, **kwargs: Any) -> dict[str, Any]:
        return await SessionSearchService.search_sessions(**kwargs)

    async def list_post_call_sessions(
        self,
        user_id: str,
        extra_user_id: str | None = None,
        extra_user_provider_filter: str | None = None,
        target_provider_filter: str | None = None,
    ) -> PostCallSessionListResponse:
        return await SessionService.get_post_call_sessions(
            user_id=user_id,
            extra_user_id=extra_user_id,
            extra_user_provider_filter=extra_user_provider_filter,
            target_provider_filter=target_provider_filter,
        )

    async def get_session(self, session_id: str, user: User) -> WorkflowResponse:
        return await SessionService.get_session_by_id(session_id=session_id, user=user)

    async def update_summary(
        self,
        session_id: str,
        user_id: str,
        conversation_summary: str,
        hcp: Optional[List[str]] = None,
        account: Optional[List[str]] = None,
    ) -> dict:
        return await SessionUpdateService.update_conversation_summary(
            session_id=session_id,
            user_id=user_id,
            conversation_summary=conversation_summary,
            hcp=hcp,
            account=account,
        )

    async def delete_session(self, session_id: str, user_id: str) -> dict:
        return await SessionService.delete_session_by_id(
            session_id=session_id, user_id=user_id
        )

    async def get_run_status(self, session_id: str, user_id: str, run_id: str):
        return await SessionService.get_run_status(
            session_id=session_id, user_id=user_id, run_id=run_id
        )

    async def document_download_link(
        self, session_id: str, document_path: str
    ) -> Optional[str]:
        return await SessionService.generate_document_presigned_url(
            session_id, document_path
        )

    async def set_pin(self, session_id: str, user_id: str, pinned: bool) -> bool:
        """False when the session doesn't exist, isn't the user's, or is deleted."""
        async with async_transaction() as db:
            return await SessionRepository(db).set_pin_flag_async(
                session_id, user_id, pinned
            )

    # ---------- for call logging (phase 2) ----------

    async def get_session_row(self, session_id: str) -> dict | None:
        """The session as the old ``session_repository.get_by_session_id_async``
        returned it (API-shaped dict), or None."""
        return await session_repo_get_async(session_id)

    async def get_session_metadata(self, session_id: str, user: User) -> dict:
        return await SessionService.get_session_metadata(session_id, user)

    def upsert_session_extract(
        self,
        session_id: str,
        payload: dict[str, Any],
        user_id: str | None = None,
        provider_user_id: str | None = None,
        tenant_id: str | None = None,
    ) -> str | None:
        """Old ``session_extracts_repository.upsert``: one transaction."""
        with transaction() as db:
            return SessionExtractsRepository(db).upsert(
                session_id,
                payload,
                user_id=user_id,
                provider_user_id=provider_user_id,
                tenant_id=tenant_id,
            )

    async def save_voice_call_run(self, *args: Any, **kwargs: Any) -> None:
        """Old ``run_repository.save_voice_call_run`` (same arguments)."""
        with transaction() as db:
            await RunRepository(db).save_voice_call_run(*args, **kwargs)

    def get_session_extract(self, session_id: str) -> dict | None:
        """The session's ``session_extracts`` row (old
        ``session_extracts_repository.get_by_session_id``), or None."""
        with transaction() as db:
            return SessionExtractsRepository(db).get_by_session_id(session_id)

    # ---------- for analytics (phase 7) ----------

    # get_session_row_sync and list_runs: shared with orchestration, below.

    def list_runs_created_in_range(self, *args: Any, **kwargs: Any) -> list:
        """Runs created in a window (old ``run_repository
        .list_runs_created_in_range``, same arguments). One transaction."""
        with transaction() as db:
            return RunRepository(db).list_runs_created_in_range(*args, **kwargs)

    def list_sessions_created_in_range(self, *args: Any, **kwargs: Any) -> list:
        """Old ``session_repository.list_sessions_created_in_range``."""
        with transaction() as db:
            return SessionRepository(db).list_sessions_created_in_range(*args, **kwargs)

    def list_all_sessions(self, *args: Any, **kwargs: Any) -> list:
        """Old ``session_repository.list_all_sessions``."""
        with transaction() as db:
            return SessionRepository(db).list_all_sessions(*args, **kwargs)

    def list_all_runs(self, *args: Any, **kwargs: Any) -> list:
        """Old ``run_repository.list_all_runs``."""
        with transaction() as db:
            return RunRepository(db).list_all_runs(*args, **kwargs)

    def count_runs(self, session_id: str) -> int:
        """Old ``run_repository.count_by_session_id``."""
        with transaction() as db:
            return RunRepository(db).count_by_session_id(session_id)

    def list_feedbacks_created_in_range(self, *args: Any, **kwargs: Any) -> list:
        """Old ``feedback_repository.list_feedbacks_created_in_range``."""
        with transaction() as db:
            return FeedbackRepository(db).list_feedbacks_created_in_range(
                *args, **kwargs
            )

    def list_all_feedbacks(self, *args: Any, **kwargs: Any) -> list:
        """Old ``feedback_repository.list_all_feedbacks``."""
        with transaction() as db:
            return FeedbackRepository(db).list_all_feedbacks(*args, **kwargs)

    async def set_submission_status(self, session_id: str, status: str) -> bool:
        """Old ``session_repository.set_submission_status_async``: never raises,
        a failed write is logged and answered with False."""
        return await session_repo_set_submission_status_async(session_id, status)

    # ---------- for call logging v1 (phase 2b) ----------

    async def update_integration_status(
        self,
        session_id: str,
        user_id: str,
        integration_type: str,
        new_status: str,
        user_email: Optional[str] = None,
    ) -> dict:
        return await SessionService.update_integration_status(
            session_id, user_id, integration_type, new_status, user_email
        )

    async def update_session_fields(
        self,
        session_id: str,
        user_id: str,
        fields: dict,
        user_email: Optional[str] = None,
    ) -> dict:
        return await SessionService.update_session_fields(
            session_id, user_id, fields, user_email
        )

    def crm_v1_requires_hcp_site_corp(self, tenant: Optional[str] = None) -> bool:
        """Whether this tenant's v1 CRM gate needs an HCP with site + corp."""
        return SessionService._crm_v1_requires_hcp_site_corp(tenant)

    # ---------- for orchestration (phase 5): the old repository calls ----------

    def get_session_row_sync(self, session_id: str) -> dict | None:
        """Old ``session_repository.get_by_session_id``."""
        with transaction() as db:
            return SessionRepository(db).get_by_session_id(session_id)

    async def upsert_session(self, item: dict) -> bool:
        """Old ``session_repository.upsert_from_item_async``."""
        async with async_transaction() as db:
            return await SessionRepository(db).upsert_from_item_async(item)

    def update_session_sync(self, session_id: str, **fields: Any) -> bool:
        """Old ``session_repository.update`` (sync; one transaction)."""
        with transaction() as db:
            return SessionRepository(db).update(session_id, **fields)

    async def update_session(self, session_id: str, **fields: Any) -> bool:
        """Old ``session_repository.update_async``."""
        async with async_transaction() as db:
            return await SessionRepository(db).update_async(session_id, **fields)

    async def store_call_id(self, session_id: str, user_id: str, call_id: str) -> bool:
        """Old ``session_repository.store_call_id_async``."""
        async with async_transaction() as db:
            return await SessionRepository(db).store_call_id_async(
                session_id, user_id, call_id
            )

    def get_run(self, session_id: str, run_id: str) -> dict | None:
        """Old ``run_repository.get_by_session_id_and_run_id``."""
        with transaction() as db:
            return RunRepository(db).get_by_session_id_and_run_id(session_id, run_id)

    def list_runs(self, session_id: str) -> list:
        """Old ``run_repository.list_by_session_id``."""
        with transaction() as db:
            return RunRepository(db).list_by_session_id(session_id)

    def upsert_run(self, item: dict) -> bool:
        """Old ``run_repository.upsert_run_from_dynamodb_item``."""
        with transaction() as db:
            return RunRepository(db).upsert_run_from_dynamodb_item(item)

    # ---------- feedback ----------

    async def owns_session(self, session_id: str, user_id: str) -> bool:
        return await FeedbackService.verify_session_ownership(session_id, user_id)

    async def add_feedback(
        self, feedback_request: FeedbackRequest, user_id: str
    ) -> Feedback:
        return await FeedbackService.create_feedback(feedback_request, user_id)

    async def list_feedback(self, session_id: str, user_id: str) -> list[Feedback]:
        return await FeedbackService.get_feedback_by_session(session_id, user_id)

    # ---------- preferences ----------

    async def get_preferences(self, user_id: str) -> Optional[dict[str, Any]]:
        return await self._preferences.get_user_preferences(user_id)

    async def update_notification_preferences(
        self,
        user_id: str,
        device_token: str,
        push_notification_enabled: bool,
        tenant_id: str = "",
    ) -> dict[str, Any]:
        return await self._preferences.update_notification_preferences(
            user_id=user_id,
            device_token=device_token,
            push_notification_enabled=push_notification_enabled,
            tenant_id=tenant_id,
        )


__all__ = ["Conversations"]
