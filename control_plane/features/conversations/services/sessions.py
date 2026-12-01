"""Sessions: list, search pages, detail, delete, run status, document links,
integration status and field updates.

Copied from ``session/services/session.py``. Changes:
- Repository calls go through ``SessionRepository`` / ``RunRepository`` in one
  transaction each: the module-level ``session_repo_*`` / ``run_repo_*``
  helpers below keep the old aliases' names and answers.
- ``TENANT_NAME`` and ``SYSTEM_SUPER_ADMIN_LIST`` come from Settings
  (``deployment.tenant_name``, ``auth.system_super_admin_list``).
- ``User`` and ``BASE_APPLICATION_ROLES`` are the auth copies
  (``control_plane.auth``); OpenSearch is ``connectors.search`` (phase 0);
  feedback and HCP-name helpers are this feature's copies.
- The CRM call lookup, call-record reads and CRM name mappings go through
  ``CallLogging`` (phase 2), imported when first used because call_logging
  imports this feature.
- The client's tenant config and CRM-v1 gate come from its pack
  (``client_extensions(tenant)``, as the old registry chose them; client packs
  step 1).
"""

import uuid
from datetime import datetime, timezone
from typing import Any, List, Optional

from libs.aws.s3_utils import (
    find_and_generate_pdf_presigned_url,
    generate_presigned_url,
)
from libs.data_models.session.session_models import (
    HCPInfo,
    PostCallSessionItem,
    PostCallSessionListResponse,
    SessionAccount,
    SessionListItem,
    SessionListItemV2,
    SessionListResponse,
    SessionListResponseV2,
)
from libs.data_models.session.submission_status import (
    UNSUBMITTED,
    effective_submission_status,
)
from libs.data_models.workflow.workflow_models import (
    ConstructSessionIntegration,
    RunData,
    SessionIntegrations,
    WorkflowResponse,
)
from libs.doc_mgmt_sdk.client import get_doc_mgmt_client, use_doc_mgmt
from libs.logging.logging import get_logger
from libs.seeders.persona_cache_service import persona_cache_service
from libs.utils.redact_sensitive_content import redact_sensitive_content

from control_plane.auth import Role as BASE_APPLICATION_ROLES
from control_plane.auth import User
from control_plane.config import get_settings
from control_plane.connectors.search import get_search
from control_plane.database.engine import async_transaction, transaction
from control_plane.features.conversations.domain.hcp_names import (
    account_names_from_hcps,
    hcp_names_from_hcps,
)
from control_plane.features.conversations.repositories.runs import RunRepository
from control_plane.features.conversations.repositories.sessions import (
    SessionRepository,
)
from control_plane.features.conversations.services.feedback import FeedbackService
from control_plane.features.conversations.services.session_search import (
    build_pagination,
)
from control_plane.tenancy import replace_medical_terms, session_flags, tenant_key

logger = get_logger(__name__)


def feature_extraction_exists(session_id: str) -> bool:
    """Whether a feature extraction row exists (analytics owns the table).
    Imported when called: analytics reads conversations."""
    from control_plane.features.analytics import Analytics

    return Analytics.feature_extraction_exists(session_id)


# ---------- call logging (its public class; imported on first use) ----------


def _call_logging():
    """``CallLogging()``. Imported here, not at the top: call_logging imports
    this feature (``Conversations``)."""
    from control_plane.features.call_logging import CallLogging

    return CallLogging()


def lookup_existing_call(tenant: str, session_id: str) -> dict | None:
    """The session's CRM v2 call (was ``integrations.v2...lookup_existing_call``)."""
    return _call_logging().lookup_existing_call(tenant, session_id)


# ---------- the old repository aliases, one transaction each ----------


async def session_repo_get_async(session_id: str) -> dict | None:
    async with async_transaction() as db:
        return await SessionRepository(db).get_by_session_id_async(session_id)


async def session_repo_list_by_user_async(user_id: str, **kwargs: Any) -> list:
    async with async_transaction() as db:
        return await SessionRepository(db).list_by_user_id_async(user_id, **kwargs)


async def session_repo_list_by_user_v2_async(
    user_id: str, tenant: str, **kwargs: Any
) -> tuple:
    async with async_transaction() as db:
        return await SessionRepository(db).list_by_user_id_v2_async(
            user_id, tenant, **kwargs
        )


async def session_repo_list_by_user_with_crm_status_async(
    user_id: str, tenant: str, **kwargs: Any
) -> list:
    async with async_transaction() as db:
        return await SessionRepository(db).list_by_user_id_with_crm_status_async(
            user_id, tenant, **kwargs
        )


async def session_repo_update_async(session_id: str, **kwargs: Any) -> bool:
    async with async_transaction() as db:
        return await SessionRepository(db).update_async(session_id, **kwargs)


async def session_repo_update_api_fields_async(
    session_id: str, api_fields: dict
) -> bool:
    async with async_transaction() as db:
        return await SessionRepository(db).update_with_api_fields_async(
            session_id, api_fields
        )


def run_repo_get(session_id: str, run_id: str) -> dict | None:
    with transaction() as db:
        return RunRepository(db).get_by_session_id_and_run_id(session_id, run_id)


def run_repo_list_by_session_id(session_id: str) -> list:
    with transaction() as db:
        return RunRepository(db).list_by_session_id(session_id)


# Personas that never use the post-call CRM draft flow. Data-driven so
# adding a role is a one-line change; tenant-agnostic because personas a
# tenant doesn't define always resolve to False.
CRM_EXCLUDED_PERSONAS: frozenset[str] = frozenset({"tll"})

# Must stay in sync with
_MSL_INSIGHTS_EMPTY_FALLBACK = "No Medical Insights Found"


def _post_call_transcript_ready(runs: List[RunData]) -> bool:
    """True iff at least one run in this session has non-empty messages.

    Used to gate post-call summary visibility on transcript availability:
    in the post-call pipeline, the summary is persisted before the transcript,
    so the refresh endpoint can briefly return a summary with no underlying
    transcript. We suppress the summary until at least one run with messages
    exists.
    """
    return any(run.messages for run in runs)


class SessionNotFoundError(Exception):
    """The requested session does not exist or has been deleted."""


class SessionService:
    @staticmethod
    async def get_session_by_id(session_id: str, user: User) -> WorkflowResponse:
        """Get session data with all runs by session ID."""
        # if not SESSION_TABLE_NAME or not RUNS_TABLE_NAME:
        #     raise Exception(...)
        user_id = user.sub or user.id

        # Get session data
        session_data = await SessionService._get_session_data(session_id)
        if not session_data:
            raise SessionNotFoundError(f"Session {session_id} not found")

        # Check if session is deleted
        if session_data.get("deletedAt"):
            raise SessionNotFoundError(f"Session {session_id} has been deleted")

        # Verify user access
        is_super_admin: bool = (
            user.role == BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value
        )

        # Skip access check for super admins
        if not is_super_admin and session_data.get("userId") != user_id:
            raise Exception("Access denied to this session")

        # Get all feedback for this session
        feedback_list = await FeedbackService.get_feedback_by_session(
            session_id, user_id
        )

        conversation_summary = session_data.get("conversationSummary")
        conversation_summary_feedback = None
        msl_insights_text = session_data.get("mslInsights")
        msl_insights_feedback = None
        for feedback in feedback_list:
            if not feedback.message:
                continue
            if conversation_summary and feedback.message == conversation_summary:
                conversation_summary_feedback = {
                    "feedback_id": feedback.id,
                    "sentiment": feedback.sentiment,
                }
            if msl_insights_text and feedback.message == msl_insights_text:
                msl_insights_feedback = {
                    "feedback_id": feedback.id,
                    "sentiment": feedback.sentiment,
                }

        tenant_id = tenant_key()

        # Get all runs for the session
        runs = await SessionService._get_session_runs(
            session_id, user_id, feedback_list, tenant_id=tenant_id
        )

        # Get actionable items and ensure it's a proper list
        actionable_items = session_data.get("actionableItems")
        if isinstance(actionable_items, str):
            actions_list = [actionable_items]
        elif actionable_items is None:
            actions_list = []
        else:
            actions_list = actionable_items

        session_type = session_data.get("sessionType", "text")
        # Hide summary fields until the transcript run has been persisted.
        # The post-call orchestrator writes the summary before the transcript,
        # so a refresh between the two writes can briefly surface a summary
        # with no underlying conversation. Tenant-agnostic by design.
        if session_type == "post_call" and not _post_call_transcript_ready(runs):
            conversation_summary = None
            conversation_summary_feedback = None
            actions_list = []
            msl_insights_text = None
            msl_insights_feedback = None
            suppress_summary_flags = True
        else:
            suppress_summary_flags = False

        msl_insights = (
            None
            if (
                msl_insights_text is None
                or str(msl_insights_text).strip() == _MSL_INSIGHTS_EMPTY_FALLBACK
            )
            else {
                "text": msl_insights_text,
                "feedback": msl_insights_feedback,
            }
        )

        # Personas excluded from the post-call CRM draft flow surface an
        # "inactive" integration so the frontend disables every CRM affordance.
        provider_user_id = session_data.get("providerUserId") or user.provider_user_id
        if SessionService._is_crm_excluded_persona(tenant_id, provider_user_id):
            integrations = SessionService._crm_inactive_integration()
        else:
            session_integration_request = ConstructSessionIntegration(
                session_type=session_data.get("sessionType", "text"),
                hcp_mdm_id=session_data.get("hcpMdmId", None),
                hcp_site_id=session_data.get("hcpSiteId", None),
                hcp_corp_id=session_data.get("hcpCorpId", None),
                mode_of_interaction=session_data.get("modeOfInteraction", None),
            )
            # Eligibility is the SESSION's rep, not the caller — an admin/HQ user
            # viewing someone else's session must see that rep's own CRM v2
            # status (e.g. a persona-scoped rollout), not their own.
            crm_v2_enabled = await session_flags.is_crm_v2_enabled(
                tenant_id, provider_user_id
            )
            integrations = SessionService._construct_session_integrations(
                session_integration_request,
                session_data,
                crm_v2_enabled,
                tenant_id,
                session_id,
            )

        can_edit_conversation_summary = (
            effective_submission_status(
                session_data.get("submissionStatus"),
                session_data.get("submissionStatusUpdatedAt"),
                feature_extraction_exists(session_id),
            )
            == UNSUBMITTED
        )

        # HCP + account names for this session, surfaced at the response root.
        # Tenant-agnostic: reads whatever names the workflow persisted onto the
        # ``hcps`` items (name resolution itself is tenant-specific).
        hcps_raw = session_data.get("hcps")
        hcp_names = hcp_names_from_hcps(hcps_raw)
        account_names = account_names_from_hcps(hcps_raw)

        return WorkflowResponse(
            session_id=session_id,
            session_start_type=session_data.get("sessionType", "text"),
            user_id=user_id,
            provider_user_id=session_data.get("providerUserId"),
            user_role="user",  # Default role, can be enhanced later,
            conversation_summary={
                "text_summary": conversation_summary,
                "actions": actions_list,
                "feedback": conversation_summary_feedback,
                "ae_flag": (
                    None if suppress_summary_flags else session_data.get("aeFlag")
                ),
                "pc_flag": (
                    None if suppress_summary_flags else session_data.get("pcFlag")
                ),
            },
            msl_insights=msl_insights,
            runs=runs,
            created_at=session_data.get("createdAt", 0),
            updated_at=session_data.get("updatedAt", 0),
            integrations=[integrations],
            can_edit_conversation_summary=can_edit_conversation_summary,
            hcp=hcp_names,
            account=account_names,
            # No alerts session-history join here: the session-detail path
            # deliberately does NOT call the tenant's alert source. That live
            # pull put an upstream dependency (J&J's AIDA/Savant
            # /api/core/v1/alerts) on the critical path of every session open
            # — its 500s were retried 4x by HTTPHelper and reported to Sentry
            # on every request (acme-HARNESS-BACKEND-93/94) even though the
            # failure was already swallowed. `WorkflowResponse.alerts` stays
            # None; the alerts panel (GET /api/alerts) is the one place that
            # reads the source live.
        )

    @staticmethod
    def _crm_v1_requires_hcp_site_corp(tenant: str = None) -> bool:
        """Whether this tenant's v1 CRM gate needs a captured HCP with site+corp.

        Single source of truth for the gate. Callers with a resolved tenant pass
        it; callers without one rely on the per-tenant deploy env
        (``TENANT_NAME``) fallback.

        The answer comes from the tenant's ``TenantConfigProvider`` so no tenant
        name is hardcoded here — this module ships in every tenant image, and
        per-tenant images are built with the other tenants' packages stripped
        out. An unknown tenant, or one shipping no config provider, keeps the
        strict (historical) behavior.
        """
        from control_plane.tenancy import (
            TenantConfigSource,
            client_extensions,
            resolve_client_alias,
        )

        tenant = str(tenant or get_settings().deployment.tenant_name).strip().lower()
        if not tenant:
            return True

        tenant_id = resolve_client_alias(tenant)
        try:
            provider = client_extensions(tenant_id).get(TenantConfigSource)
        except LookupError:
            # No config module for this tenant — stripped from this tenant
            # image, or simply not a tenant we ship.
            return True
        except ImportError as exc:
            # The registry only converts a missing *leaf* module into a
            # LookupError; an absent tenant package surfaces raw. Anything else
            # is a genuinely broken import and must not be masked.
            missing = getattr(exc, "name", "") or ""
            if not f"libs.tenant_configs.{tenant_id}".startswith(missing):
                raise
            return True
        except (ValueError, TypeError):
            logger.warning(
                "Malformed tenant config provider for tenant=%r; "
                "defaulting the v1 CRM gate to strict",
                tenant_id,
            )
            return True
        return bool(provider.crm_v1_requires_hcp_site_corp())

    @staticmethod
    def _has_hcp_with_site_and_corp(
        request: ConstructSessionIntegration, session_data: dict = None
    ) -> bool:
        if session_data:
            hcps = session_data.get("hcps") or []
            if isinstance(hcps, list):
                for hcp in hcps:
                    if not isinstance(hcp, dict):
                        continue
                    hcp_site_id = hcp.get("hcp_site_id") or hcp.get("hcpSiteId")
                    hcp_corp_id = hcp.get("hcp_corp_id") or hcp.get("hcpCorpId")
                    if hcp_site_id and hcp_corp_id:
                        return True

        return bool(request.hcp_site_id and request.hcp_corp_id)

    @staticmethod
    def _is_crm_excluded_persona(tenant_id: str, provider_user_id: str) -> bool:
        """True if the user's persona excludes them from the CRM draft flow."""
        if not (tenant_id and provider_user_id):
            return False
        return any(
            persona_cache_service.is_user_persona(tenant_id, persona, provider_user_id)
            for persona in CRM_EXCLUDED_PERSONAS
        )

    @staticmethod
    def _crm_inactive_integration() -> SessionIntegrations:
        """CRM integration surfaced for personas excluded from the draft flow."""
        return SessionIntegrations(
            type="post_call_crm_logging",
            marketplace="crm_crm",
            status="inactive",
            display_name="CRM Integration",
            message="Coming Soon",
        )

    @staticmethod
    def _construct_session_integrations(
        request: ConstructSessionIntegration,
        session_data: dict = None,
        crm_v2_enabled: bool = False,
        tenant: str = None,
        session_id: str = None,
    ):
        # Cutoff date: Feb 14, 2026 - sessions before this date have CRM unavailable
        CUTOFF_DATE = datetime(2026, 2, 14, 0, 0, 0, tzinfo=timezone.utc)

        if session_data:
            session_created_at = session_data.get("createdAt", 0)
            # createdAt is Unix timestamp in milliseconds (DynamoDB returns Decimal)
            session_datetime = datetime.fromtimestamp(
                float(session_created_at) / 1000, tz=timezone.utc
            )

            if session_datetime < CUTOFF_DATE:
                return SessionIntegrations(
                    type="post_call_crm_logging",
                    marketplace="crm_crm",
                    status="unavailable",
                    display_name="CRM Integration Unavailable",
                    message=f"Post-call CRM logging is unavailable for sessions before {CUTOFF_DATE.strftime('%B %d, %Y')}",
                )

        mode_of_interaction = (
            session_data.get("modeOfInteraction", None) if session_data else None
        )

        # This v1 gate checks `hcp_site_id`/`hcp_corp_id` — fields no longer
        # populated by extraction (HcpInfo only emits clienta_id/site_of_care_id now),
        # so it would otherwise always report "data missing" regardless of what's
        # actually there. CRM v2 has its own separate readiness flow (session
        # extracts, confirmed external_call_id, etc.), so skip this v1-only check
        # entirely once a tenant is on v2. Tenants that opt out via
        # `crm_v1_requires_hcp_site_corp` also skip it: their reps may open a
        # CRM draft without a captured HCP/HCO and select one manually in the
        # form (the account requirement is enforced at the Crm write layer).
        if (
            not crm_v2_enabled
            and SessionService._crm_v1_requires_hcp_site_corp(tenant)
            and not SessionService._has_hcp_with_site_and_corp(request, session_data)
        ):
            return SessionIntegrations(
                type="post_call_crm_logging",
                marketplace="crm_crm",
                status="unavailable",
                display_name="CRM Integration Unavailable",
                message="I'm unable to create a CRM draft because the data is missing.",
            )

        if not request.mode_of_interaction:
            mode_of_interaction = "Other"
        missing_values = []
        if not request.session_type == "post_call":
            missing_values.append("Post Call session type")

        if missing_values:
            return SessionIntegrations(
                type="post_call_crm_logging",
                marketplace="crm_crm",
                status="unavailable",
                display_name="CRM Integration Unavailable",
                message=f"This call is missing {', '.join(missing_values)}. Please start a new note to see the CRM draft",
            )

        # Check if integration has been drafted
        integration_status = "available"
        display_name = "Log this call note"
        message = ""
        warning = None
        duplicate_session_id = None

        if crm_v2_enabled and tenant and session_id:
            # CRM v2's own system of record (crm_call_records) — not the v1
            # post_call_crm_logging_status column, which v2 never writes to.
            existing = lookup_existing_call(tenant, session_id)
            if existing and existing.get("external_call_id"):
                external_call_id = existing["external_call_id"]
                # Most-advanced-wins across ALL rows sharing this external_call_id,
                # not just this session's own row — a rep can open the same planned
                # call from two different Harness sessions (e.g. re-opened later)
                # and submit from only one; the other session's row (a "confirmed
                # planned call" inbound row with no owning session, or its own
                # stale outbound row) never gets touched again on its own. No live
                # CRM call needed — whichever local row is furthest along already
                # reflects reality.
                best_status = _call_logging().find_best_status_by_external_call_id(
                    tenant, external_call_id
                )
                status = best_status or existing.get("status")
                if status == "SUBMITTED":
                    integration_status = "submitted"
                    display_name = "View Call Note"
                else:  # SAVED / PLANNED / FAILED / anything else not yet submitted
                    integration_status = "drafted"
                    display_name = "Edit Call Note"
                # This session's own row didn't necessarily do the logging — a
                # DIFFERENT session sharing this external_call_id may have. Warn
                # the rep and point them at whichever session actually owns it.
                logging_session = (
                    _call_logging().find_logging_session_for_external_call_id(
                        tenant, external_call_id
                    )
                )
                other_session_id = (logging_session or {}).get("session_id")
                if other_session_id and other_session_id != session_id:
                    duplicate_session_id = other_session_id
                    warning = (
                        "Note: this call is a duplicate of another session — it "
                        "was already logged from a different session."
                    )
        elif session_data:
            stored_status = session_data.get("post_call_crm_logging_status")
            if stored_status == "drafted":
                integration_status = "drafted"
                display_name = "Call note drafted"
            elif stored_status == "submitted":
                integration_status = "submitted"
                display_name = "Call note submitted"

        return SessionIntegrations(
            type="post_call_crm_logging",
            marketplace="crm_crm",
            status=integration_status,
            display_name=display_name,
            message=message,
            warning=warning,
            duplicate_session_id=duplicate_session_id,
        )

    @staticmethod
    async def _get_session_data(session_id: str) -> dict:
        """Get session data from PostgreSQL (read-from-PG during migration)."""
        try:
            data = await session_repo_get_async(session_id)
            return data if data else {}
        except Exception as e:
            logger.error(f"Error getting session data: {e}")
            raise

    @staticmethod
    async def _get_session_runs(
        session_id: str,
        user_id: str,
        feedback_list: List[Any],
        tenant_id: Optional[str] = None,
    ) -> List[RunData]:
        """Get all runs for a session formatted as RunData objects (read from PG)."""
        try:
            items = run_repo_list_by_session_id(session_id)

            # Create a feedback lookup map by message_id
            feedback_map = {}
            for feedback in feedback_list:
                if feedback.message_id:
                    feedback_map[feedback.message_id] = {
                        "feedback_id": feedback.id,
                        "sentiment": feedback.sentiment,
                    }

            runs = []
            for item in items:
                # Voice tool calls create internal analysis runs. They are already
                # represented in the parent voice transcript as tool calls/results,
                # so do not surface them as user-authored text runs in session history.
                if item.get("externalVoiceToolCallId"):
                    continue

                data = item.get("data") or {}
                messages = data.get("messages", [])
                run_type = data.get("run_type", "text")

                # Add feedback to messages that have it and apply redaction
                for message in messages:
                    message_data = message.get("data", {})
                    additional_kwargs = message_data.get("additional_kwargs", {})
                    message_id = additional_kwargs.get("message_id")

                    # Apply redaction only for voice and post_call run types
                    if run_type in ["voice", "post_call"]:
                        content = message_data.get("content")
                        if isinstance(content, str):
                            # Redact string content directly
                            message_data["content"] = redact_sensitive_content(content)
                        elif isinstance(content, list):
                            # Handle list content (AI messages with content blocks)
                            for content_item in content:
                                if (
                                    isinstance(content_item, dict)
                                    and content_item.get("type") == "text"
                                ):
                                    original_text = content_item.get("text", "")
                                    content_item["text"] = redact_sensitive_content(
                                        original_text
                                    )

                    if message_id and message_id in feedback_map:
                        message_data["feedback"] = feedback_map[message_id]

                runs.append(
                    RunData(
                        run_id=item.get("runId"),
                        timestamp=str(item.get("createdAt")),
                        run_type=data.get("run_type", "text"),
                        call_id=data.get("call_id"),
                        thread_id=item.get("runId"),
                        messages=messages,
                        external_voice_tool_call_id=item.get("externalVoiceToolCallId"),
                        summary_upto_this_run=replace_medical_terms(
                            data.get("summary_upto_this_run", ""), tenant_id=tenant_id
                        ),
                    )
                )

            return runs

        except Exception as e:
            logger.error(f"Error getting session runs: {e}")
            raise

    @staticmethod
    async def get_all_sessions(
        user_id: str, tenant_id: Optional[str] = None
    ) -> SessionListResponse:
        """Get all sessions for a user from PostgreSQL, each carrying both
        "was this call submitted?" signals from the same query (see
        session_repository.list_by_user_id_with_crm_status_async).

        ``crm_call_logged`` is True when the CRM says SUBMITTED *or*, failing
        that, when the session's "Agree & Submit" request is processing or
        submitted (``effective_submission_status``), which is how reps with no
        CRM integration still show as submitted. ``submission_source`` records
        which signal decided it: ``"crm"`` takes precedence over
        ``"post_call"``."""
        try:
            items = await session_repo_list_by_user_with_crm_status_async(
                user_id,
                tenant_id or tenant_key(),
                limit=500,
                exclude_deleted=True,
            )
            sessions = [
                SessionListItem(**SessionService._list_item_fields(item))
                for item in items
                if (item.get("sessionType") or "text") != "post_call"
                or item.get("callId")
            ]
            return SessionListResponse(sessions=sessions)
        except Exception as e:
            logger.error(f"Error getting all sessions: {e}")
            raise

    @staticmethod
    def _list_item_fields(item: dict) -> dict:
        """Repository row -> the SessionListItem fields (shared by v1 and v2)."""
        st = item.get("sessionType") or "text"
        title = item.get("sessionTitle")
        if not title:
            title = (
                "Voice Session"
                if st == "voice"
                else ("Post Call Session" if st == "post_call" else "Text Session")
            )
        crm_submitted = item.get("crmCallStatus") == "SUBMITTED"
        # "processing" is reported as submitted too; only a failed / never-made
        # submit shows as unsubmitted.
        post_call_status = effective_submission_status(
            item.get("submissionStatus"),
            item.get("submissionStatusUpdatedAt"),
            bool(item.get("postCallFeatureExtracted")),
        )
        submitted = crm_submitted or post_call_status != UNSUBMITTED
        return dict(
            session_id=item.get("sessionId"),
            session_title=title,
            session_type=st,
            created=int(item.get("createdAt") or 0),
            last_modified=int(item.get("updatedAt") or 0),
            source=item.get("source"),
            crm_call_logged=submitted,
            submission_source="crm"
            if crm_submitted
            else ("post_call" if submitted else None),
        )

    @staticmethod
    def _extract_accounts(
        hcps: Any, account: Any, name_cache: dict
    ) -> List[SessionAccount]:
        """session_extracts payload hcps[] / account -> [{id, name, type}].

        HCP names come from the extract (falling back to the CRM mapping when the
        extract only carried the id); the HCO id has no name in the extract, so
        it's resolved via ``external_crm_mappings`` (SITE, then HCO). Memoized in
        ``name_cache`` across the page. Best-effort: a miss leaves name None.
        """
        crm_map = _call_logging()

        def _lookup(entity_types: tuple, raw_id: str) -> Optional[str]:
            key = (entity_types, raw_id)
            if key not in name_cache:
                name_cache[key] = None
                for entity_type in entity_types:
                    try:
                        m = crm_map.get_mapping_by_type_and_acme_id(
                            entity_type, raw_id
                        )
                    except Exception:
                        m = None
                    if (m or {}).get("provider_name"):
                        name_cache[key] = m["provider_name"]
                        break
            return name_cache[key]

        accounts = []
        for h in hcps if isinstance(hcps, list) else []:
            hcp_id = (h or {}).get("hcp_id") if isinstance(h, dict) else None
            if hcp_id:
                name = h.get("hcp_name") or _lookup(("HCP",), str(hcp_id))
                accounts.append(SessionAccount(id=str(hcp_id), name=name, type="hcp"))
        hco_id = (account or {}).get("hco_id") if isinstance(account, dict) else None
        if hco_id:
            name = _lookup(("SITE", "HCO"), str(hco_id))
            accounts.append(SessionAccount(id=str(hco_id), name=name, type="hco"))
        return accounts

    @staticmethod
    async def get_all_sessions_v2(
        user_id: str,
        tenant_id: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> SessionListResponseV2:
        """Paginated v1 session list + pin state and the session_extracts accounts.

        Pinned sessions come first, each group newest first.
        """
        items, total = await session_repo_list_by_user_v2_async(
            user_id,
            tenant_id or tenant_key(),
            limit=page_size,
            offset=(page - 1) * page_size,
        )
        name_cache: dict = {}
        sessions = [
            SessionListItemV2(
                **SessionService._list_item_fields(item),
                pin_flag=bool(item.get("pinFlag")),
                accounts=SessionService._extract_accounts(
                    item.get("extractHcps"), item.get("extractAccount"), name_cache
                ),
            )
            for item in items
        ]
        return SessionListResponseV2(
            sessions=sessions, pagination=build_pagination(page, page_size, total)
        )

    @staticmethod
    async def delete_session_by_id(session_id: str, user_id: str) -> dict:
        """Soft delete a session by setting deletedAt timestamp. Write to Postgres only."""
        # if not SESSION_TABLE_NAME:
        #     raise Exception("SESSION_TABLE_NAME environment variable not configured.")

        try:
            session_item = await session_repo_get_async(session_id)
            if not session_item:
                raise Exception(f"Session {session_id} not found")

            if session_item.get("userId") != user_id:
                raise Exception("Access denied to this session")

            if session_item.get("deletedAt"):
                raise Exception("Session is already deleted")

            current_time = int(datetime.now(timezone.utc).timestamp() * 1000)

            await session_repo_update_async(
                session_id,
                deleted_at_ms=current_time,
                updated_at=current_time,
            )

            return {"message": "Session deleted successfully", "session_id": session_id}
        except Exception as e:
            logger.error(f"Error deleting session: {e}")
            raise

    @staticmethod
    async def get_run_status(session_id: str, user_id: str, run_id: str):
        """Get the status of a specific run (read from PG)."""
        try:
            session_data = await SessionService._get_session_data(session_id)
            if not session_data or session_data.get("userId") != user_id:
                raise Exception("Access denied to this run")

            run_item = run_repo_get(session_id, run_id)
            if not run_item:
                return {
                    "run_id": run_id,
                    "session_id": session_id,
                    "status": "processing",
                }

            data = run_item.get("data") or {}
            return {
                "run_id": run_id,
                "session_id": session_id,
                "status": data.get("status", "unknown"),
            }

        except Exception as e:
            logger.error(f"Error getting run status: {e}")
            raise

    @staticmethod
    async def generate_document_presigned_url(
        session_id: str,
        document_path: str,
        base_path: str = "data/unstructured/processed",
        bucket_name: Optional[str] = None,
        expiration: int = 3600,
        region: Optional[str] = None,
    ) -> Optional[str]:
        """
        Generate a presigned URL for a document with customizable base path.
        If document_path is a folder, finds the PDF file in that folder.
        If document_path is a file, generates URL directly for that file.
        Supports opensearch documents with different base paths.

        :param session_id: To verify if the session has that document id reference or not and belongs to that user
        :param document_path: Document path relative to base_path (can be folder or file)
        :param base_path: Base path prefix, defaults to "data/unstructured/processed"
        :param bucket_name: S3 bucket name, defaults to S3_BUCKET_NAME env var
        :param expiration: Time in seconds for the presigned URL to remain valid
        :param region: AWS region, defaults to AWS_REGION env var
        :param source_type: Type of document source
        :return: Presigned URL as string. If error, returns None.
        """
        # TODO: Add prerequisite checks for session_id and document id is in session and session belongs to that user

        # Handle PubMed publications: document_path is "pubmed:{pmid}"
        if document_path.startswith("pubmed:"):
            pmid = document_path[len("pubmed:") :]
            pdf_s3_key = get_search().get_publication_pdf_s3_key_by_pmid(pmid)
            if not pdf_s3_key:
                logger.warning(
                    "No pdf_s3_key found in OpenSearch for PMID %s — cannot generate presigned URL",
                    pmid,
                )
                return None
            logger.debug(
                "Generating presigned URL for PMID %s at S3 key %s", pmid, pdf_s3_key
            )
            return generate_presigned_url(pdf_s3_key, bucket_name, expiration, region)

        # Try doc mgmt, then OpenSearch, for documents indexed by search
        search_presigned_url = (
            await SessionService.get_document_presigned_url_from_search(
                document_path, bucket_name, expiration, region
            )
        )
        if search_presigned_url:
            return search_presigned_url

        # Fallback to previous implementation
        logger.debug(
            f"Document not found in doc mgmt or OpenSearch, using fallback logic for: {document_path}"
        )
        # Default handling for regular documents
        # Check if document_path looks like a file (has an extension) or folder
        if "." in document_path.split("/")[-1]:
            # Treat as file path - use existing logic
            object_key = f"{base_path.rstrip('/')}/{document_path.lstrip('/')}"
            return generate_presigned_url(object_key, bucket_name, expiration, region)
        else:
            # Treat as folder path - find PDF in the folder
            return find_and_generate_pdf_presigned_url(
                document_path, base_path, bucket_name, expiration, region
            )

    @staticmethod
    def _is_uuid(value: str) -> bool:
        try:
            uuid.UUID(value)
            return True
        except ValueError:
            return False

    @staticmethod
    async def get_document_presigned_url_from_search(
        document_id: str,
        bucket_name: Optional[str] = None,
        expiration: int = 3600,
        region: Optional[str] = None,
    ) -> Optional[str]:
        """
        Get a presigned document URL from whichever search backend has it indexed:
        doc mgmt (preferred, only for real document UUIDs, behind USE_DOC_MGMT) first,
        then OpenSearch.

        Args:
            document_id: Document ID to search for
            bucket_name: S3 bucket name, used when building a URL from an OpenSearch path
            expiration: Time in seconds for the presigned URL to remain valid
            region: AWS region, used when building a URL from an OpenSearch path

        Returns:
            Presigned URL if found in either backend, None otherwise
        """
        if use_doc_mgmt() and SessionService._is_uuid(document_id):
            try:
                file_data = await get_doc_mgmt_client().get_document_file_url(
                    document_id
                )
                if file_data and file_data.get("url"):
                    logger.debug(
                        f"Retrieved presigned URL from doc mgmt for document {document_id}"
                    )
                    return file_data["url"]
                logger.debug(
                    f"No file URL found in doc mgmt for document {document_id}"
                )
            except Exception as e:
                logger.error(
                    f"Error getting document file URL from doc mgmt for {document_id}: {e}"
                )

        try:
            pdf_path = get_search().get_document_path_by_id(document_id)
            if pdf_path:
                logger.debug(
                    f"Retrieved PDF path from OpenSearch for document {document_id}: {pdf_path}"
                )
                return generate_presigned_url(
                    pdf_path.lstrip("/"), bucket_name, expiration, region
                )
            logger.debug(f"No PDF path found in OpenSearch for document {document_id}")
            return None
        except Exception as e:
            logger.error(
                f"Error getting document path from OpenSearch for {document_id}: {e}"
            )
            return None

    @staticmethod
    @staticmethod
    def _resolve_hcp_display(
        hcps: Any, hcp_cache: dict, site_cache: dict
    ) -> tuple[str, str]:
        """Derive (hcp_name, site) for the primary HCP when hcps carry only ids.

        One client's post-call pipeline persists hcps as ``{clienta_id, site_of_care_id}``
        (no name), so the list's hcpName/site come back empty. Resolve the ids to
        display names via ``external_crm_mappings`` (HCP/SITE ``provider_name``) —
        the same mapping source CRM v2 prefill uses. Also reads the shared-shape
        keys (hcp_mdm_id / hcp_site_id) for non-pipeline sessions. Results are
        memoized per id in the caller-supplied caches. Best-effort: any miss → "".
        """
        crm_map = _call_logging()

        if not isinstance(hcps, list) or not hcps or not isinstance(hcps[0], dict):
            return "", ""
        primary = hcps[0]
        hcp_id = (
            primary.get("clienta_id")
            or primary.get("hcp_mdm_id")
            or primary.get("mdm_id")
            or primary.get("hcpMdmId")
        )
        site_id = (
            primary.get("site_of_care_id")
            or primary.get("hcp_site_id")
            or primary.get("hcpSiteId")
        )

        def _name(entity_type: str, raw_id: Any, cache: dict) -> str:
            if raw_id in (None, ""):
                return ""
            key = str(raw_id)
            if key not in cache:
                try:
                    m = crm_map.get_mapping_by_type_and_acme_id(entity_type, key)
                    cache[key] = (m or {}).get("provider_name") or ""
                except Exception:
                    cache[key] = ""
            return cache[key]

        return _name("HCP", hcp_id, hcp_cache), _name("SITE", site_id, site_cache)

    @staticmethod
    def _filter_by_provider_user_id(
        items: list[dict], provider_user_id: str
    ) -> list[dict]:
        target = provider_user_id.strip().lower()
        return [
            item
            for item in items
            if (item.get("providerUserId") or "").strip().lower() == target
        ]

    async def get_post_call_sessions(
        user_id: str,
        extra_user_id: str | None = None,
        extra_user_provider_filter: str | None = None,
        target_provider_filter: str | None = None,
    ) -> PostCallSessionListResponse:
        """Get all post_call sessions for a user from PostgreSQL.

        ``extra_user_id``, when provided (and different from ``user_id``), is
        an additional owner whose sessions are UNIONed in — used for the
        admin-viewing-a-rep's-calendar case, where the admin's own
        self-created sessions (``Session.user_id`` = the admin's own sub, see
        ``VapiProxyService._create_session_record``) must still surface
        alongside the resolved rep's sessions. ``extra_user_provider_filter``
        restricts that union to sessions whose ``providerUserId`` matches the
        rep currently being viewed — the admin may have started sessions on
        behalf of OTHER reps too, and those must not leak into this rep's
        calendar.

        ``target_provider_filter`` applies that same ``providerUserId``
        restriction to the PRIMARY ``user_id`` query instead — used when the
        selected rep couldn't be resolved to their own identity (never logged
        in themselves), so ``user_id`` is the admin's own sub standing in for
        the rep. Without this, an unresolved rep would show the admin's
        entire, unfiltered call history instead of just the calls logged for
        that rep.

        Deduped by session_id and re-sorted by created_at desc to preserve
        the single-user ordering contract.
        """
        try:
            items = await session_repo_list_by_user_async(
                user_id,
                session_type="post_call",
                limit=500,
                exclude_deleted=True,
            )
            if target_provider_filter:
                items = SessionService._filter_by_provider_user_id(
                    items, target_provider_filter
                )
            if extra_user_id and extra_user_id != user_id:
                extra_items = await session_repo_list_by_user_async(
                    extra_user_id,
                    session_type="post_call",
                    limit=500,
                    exclude_deleted=True,
                )
                if extra_user_provider_filter:
                    extra_items = SessionService._filter_by_provider_user_id(
                        extra_items, extra_user_provider_filter
                    )
                seen_session_ids = {
                    item.get("sessionId") for item in items if item.get("sessionId")
                }
                items = items + [
                    item
                    for item in extra_items
                    if item.get("sessionId") not in seen_session_ids
                ]
                items.sort(key=lambda item: item.get("createdAt", 0), reverse=True)
            sessions = []
            # Per-request caches for resolving display name/site from HCP ids (the
            # ClientA post-call pipeline stores hcps as {clienta_id, site_of_care_id} with no
            # name). Keyed by id so repeat HCPs across sessions hit the DB once.
            hcp_name_cache: dict[str, str] = {}
            site_name_cache: dict[str, str] = {}
            # Resolve each session's linked CRM call (if any) so the calendar can
            # merge this session's pill with its matching CRM v2 calendar event
            # instead of showing both. Best-effort — CRM v2 is ClientA-only today.
            # One batched query up front for every session in this page (not one
            # query per session inside the loop below — up to 500 sessions would
            # otherwise mean 500 round-trips on a list endpoint that previously
            # never touched crm_call_records at all).
            tenant = tenant_key()
            external_call_id_by_session: dict[str, str] = {}
            if tenant:
                try:
                    all_session_ids = [
                        sid for item in items if (sid := item.get("sessionId"))
                    ]
                    external_call_id_by_session = (
                        _call_logging().find_external_call_ids_for_sessions(
                            tenant, all_session_ids
                        )
                    )
                except Exception as e:
                    logger.warning(
                        "[get_post_call_sessions] batched crm lookup failed: %s", e
                    )

            for item in items:
                session_id = item.get("sessionId")
                created_at = item.get("createdAt", 0)
                updated_at = item.get("updatedAt", 0)

                # Extract meeting timing information
                meeting_date = item.get("meetingDate") or ""
                meeting_start_time = item.get("meetingStartTime") or ""
                meeting_end_time = item.get("meetingEndTime") or ""

                # Extract timezone-aware fields from the session data
                meeting_start_time_utc = item.get("meetingStartTimeUtc") or ""
                meeting_end_time_utc = item.get("meetingEndTimeUtc") or ""
                meeting_timezone = item.get("meetingTimezone") or ""

                # start_timestamp and end_timestamp use meeting times if available, otherwise null
                start_timestamp = ""
                end_timestamp = ""

                if meeting_date and meeting_start_time:
                    # Only create timestamps if both date and time are present and not empty
                    if meeting_date.strip() and meeting_start_time.strip():
                        start_timestamp = f"{meeting_date} {meeting_start_time}"
                        if meeting_end_time and meeting_end_time.strip():
                            end_timestamp = f"{meeting_date} {meeting_end_time}"

                # Extract HCP information from session data (coerce None to "" for Pydantic)
                hcp_name = item.get("hcpName") or ""
                site = item.get("site") or ""
                # Fallback: the ClientA post-call pipeline stores hcps as
                # {clienta_id, site_of_care_id} (no name), so hcpName/site come back
                # empty. Resolve the primary HCP's ids → display name/site via the
                # CRM mappings, same source the CRM v2 prefill uses.
                if not hcp_name or not site:
                    derived_name, derived_site = SessionService._resolve_hcp_display(
                        item.get("hcps"), hcp_name_cache, site_name_cache
                    )
                    hcp_name = hcp_name or derived_name
                    site = site or derived_site
                # Check both meetingLocation (new) and location (legacy) for backward compatibility
                location = item.get("meetingLocation") or item.get("location") or ""

                # Get conversation summary
                text_summary = item.get("conversationSummary") or ""

                # Get actionable items and ensure it's a proper list
                actionable_items = item.get("actionableItems")
                if isinstance(actionable_items, str):
                    actions_list = [actionable_items]
                elif actionable_items is None:
                    actions_list = []
                else:
                    actions_list = actionable_items

                has_meaningful_data = (
                    (hcp_name and hcp_name.strip())
                    or (site and site.strip())
                    or (location and location.strip())
                    or (text_summary and text_summary.strip())
                    or (actions_list and len(actions_list) > 0)
                )

                # Only process sessions with meaningful data
                if not has_meaningful_data:
                    continue  # Skip this session and move to the next one

                # THIS session's own OUTBOUND row only (from the batched lookup
                # above) — i.e. it actually logged/submitted a call. NOT
                # lookup_existing_call(), which falls back to the generic inbound
                # "confirmed planned call" record shared by every session that
                # merely referenced the same scheduled call in its transcript.
                # Using that fallback here would report the SAME external_call_id
                # for every such session, not just the one that actually logged
                # it — the calendar's "View More" would then link to whichever
                # session happened to be found first, including one that never
                # submitted anything (a stale duplicate).
                _candidate = external_call_id_by_session.get(session_id)
                external_call_id = _candidate if isinstance(_candidate, str) else None

                # Create post call session item only for sessions with meaningful data
                post_call_session = PostCallSessionItem(
                    created_at=created_at,
                    updated_at=updated_at,
                    start_timestamp=start_timestamp,
                    end_timestamp=end_timestamp,
                    start_timestamp_utc=meeting_start_time_utc,
                    end_timestamp_utc=meeting_end_time_utc,
                    timezone=meeting_timezone,
                    location=location,
                    hcp=HCPInfo(hcp_name=hcp_name, site=site),
                    text_summary=text_summary,
                    user_id=user_id,
                    session_id=session_id,
                    actions=actions_list,
                    external_call_id=external_call_id,
                )

                sessions.append(post_call_session)

            return PostCallSessionListResponse(sessions=sessions)

        except Exception as e:
            logger.error(f"Error getting post_call sessions: {e}")
            raise

    @staticmethod
    async def get_session_metadata(session_id: str, user=Optional[User]) -> dict:
        user_id = user.sub or user.id

        """Get session metadata for integrations (session_type, hcp_site_id, hcp_corp_id, mode_of_interaction)."""
        try:
            # Get session data
            session_data = await SessionService._get_session_data(session_id)
            if not session_data:
                raise Exception(f"Session {session_id} not found")

            # Check if session is deleted
            if session_data.get("deletedAt"):
                raise Exception(f"Session {session_id} has been deleted")

            # Verify user access
            is_super_admin: bool = (
                user.role == BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value
            )

            # Skip access check for super admins
            if not is_super_admin and session_data.get("userId") != user_id:
                raise Exception("Access denied to this session")

            # Skip access check for super admins
            if not is_super_admin and session_data.get("userId") != user_id:
                raise Exception("Access denied to this session")

            # meeting_duration_minutes: from PG top-level column, or legacy completeResponse
            meeting_duration_minutes = session_data.get(
                "meeting_duration_minutes"
            ) or session_data.get("meetingDurationMinutes")
            if meeting_duration_minutes is None:
                complete_response = session_data.get("completeResponse")
                if complete_response and isinstance(complete_response, dict):
                    meeting_duration_minutes = complete_response.get(
                        "meeting_duration_minutes"
                    )

            return {
                "session_id": session_id,
                "session_type": session_data.get("sessionType"),
                "hcps": session_data.get("hcps", []),
                "tam_user_id": session_data.get("providerUserId"),
                "mode_of_interaction": session_data.get("modeOfInteraction") or "Other",
                "meeting_date": session_data.get("meetingDate"),
                "meeting_start_time": session_data.get("meetingStartTime"),
                "meeting_end_time": session_data.get("meetingEndTime"),
                "meeting_start_time_utc": session_data.get("meetingStartTimeUtc"),
                "meeting_end_time_utc": session_data.get("meetingEndTimeUtc"),
                "meeting_timezone": session_data.get("meetingTimezone"),
                "meeting_duration_minutes": meeting_duration_minutes,
                "conversation_summary": session_data.get("conversationSummary"),
                "completeResponse": session_data.get("completeResponse"),
                "post_call_crm_logging_status": session_data.get(
                    "post_call_crm_logging_status", None
                ),
                "ae_flag": session_data.get("aeFlag"),
                "pc_flag": session_data.get("pcFlag"),
                "ae_reference_number": session_data.get("aeReferenceNumber"),
                "pc_reference_number": session_data.get("pcReferenceNumber"),
                "brands": session_data.get("brands") or [],
                "post_call_discussion_classifications": session_data.get(
                    "postCallDiscussionClassifications"
                )
                or [],
                "msl_insights": session_data.get("mslInsights"),
            }

        except Exception as e:
            logger.error(f"Error getting session metadata: {e}")
            raise

    @staticmethod
    async def update_integration_status(
        session_id: str,
        user_id: str,
        integration_type: str,
        new_status: str,
        user_email: Optional[str] = None,
    ) -> dict:
        """Update integration status for a specific integration type in a session."""
        # if not SESSION_TABLE_NAME:
        #     raise Exception("SESSION_TABLE_NAME environment variable not configured.")

        try:
            # Get session data
            session_data = await SessionService._get_session_data(session_id)
            if not session_data:
                raise Exception(f"Session {session_id} not found")

            # Check if session is deleted
            if session_data.get("deletedAt"):
                raise Exception(f"Session {session_id} has been deleted")

            # Verify user access
            super_admin_list = list(get_settings().auth.system_super_admin_list)
            is_super_admin = user_email and user_email.strip() in super_admin_list

            # Skip access check for super admins
            if not is_super_admin and session_data.get("userId") != user_id:
                raise Exception("Access denied to this session")

            # Check if session has the required fields for the integration
            session_integration_request = ConstructSessionIntegration(
                session_type=session_data.get("sessionType", "text"),
                hcp_mdm_id=session_data.get("hcpMdmId", None),
                hcp_site_id=session_data.get("hcpSiteId", None),
                hcp_corp_id=session_data.get("hcpCorpId", None),
                mode_of_interaction=session_data.get("modeOfInteraction", None),
            )

            # Get current integration configuration. Eligibility is the SESSION's
            # rep, not the caller — a super-admin updating another rep's session
            # (the only way user_email != the session owner here, given the
            # access check above) must see that rep's own CRM v2 status.
            tenant_name = tenant_key()
            rep_identity = session_data.get("providerUserId") or user_email or ""
            crm_v2_enabled = await session_flags.is_crm_v2_enabled(
                tenant_name, rep_identity
            )
            current_integration = SessionService._construct_session_integrations(
                session_integration_request,
                session_data,
                crm_v2_enabled,
                tenant_name,
                session_id,
            )

            # Only update if the integration type matches and is currently available
            if (
                current_integration.type == integration_type
                and current_integration.status in ["drafted", "available"]
            ):
                # Update session with integration status. Write to Postgres only (DynamoDB write commented out).
                current_time = int(datetime.now(timezone.utc).timestamp() * 1000)

                await session_repo_update_async(
                    session_id,
                    post_call_crm_logging_status=new_status,
                    updated_at=current_time,
                )

                logger.info(
                    f"Updated integration status for session {session_id}, type {integration_type} to {new_status}"
                )

                return {
                    "message": f"Integration status updated to {new_status}",
                    "session_id": session_id,
                    "integration_type": integration_type,
                    "new_status": new_status,
                }
            else:
                raise Exception(
                    f"Integration type {integration_type} is not available for this session or doesn't match"
                )

        except Exception as e:
            logger.error(f"Error updating integration status: {e}")
            raise

    @staticmethod
    async def update_session_fields(
        session_id: str,
        user_id: str,
        fields: dict,
        user_email: Optional[str] = None,
    ) -> dict:
        """
        Update multiple fields in a session.

        Args:
            session_id: Session ID to update
            user_id: User ID for access verification
            fields: Dictionary of field names and values to update
                   Example: {"aeFlag": True, "pcFlag": False, "customField": "value"}
            user_email: User email for super admin check (optional)

        Returns:
            Dict with update confirmation

        Raises:
            Exception: If session not found, access denied, or update fails

        Example:
            await SessionService.update_session_fields(
                session_id="abc123",
                user_id="user123",
                fields={"aeFlag": True, "pcFlag": False}
            )
        """
        # if not SESSION_TABLE_NAME:
        #     raise Exception("SESSION_TABLE_NAME environment variable not configured.")

        if not fields:
            raise ValueError("No fields provided to update")

        try:
            # Get session data
            session_data = await SessionService._get_session_data(session_id)
            if not session_data:
                raise Exception(f"Session {session_id} not found")

            # Check if session is deleted
            if session_data.get("deletedAt"):
                raise Exception(f"Session {session_id} has been deleted")

            current_time = int(datetime.now(timezone.utc).timestamp() * 1000)

            await session_repo_update_api_fields_async(
                session_id,
                {**fields, "updatedAt": current_time},
            )

            logger.info(f"Updated session {session_id} fields: {list(fields.keys())}")

            return {
                "message": "Session fields updated successfully",
                "session_id": session_id,
                "updated_fields": list(fields.keys()),
            }

        except Exception as e:
            logger.error(f"Error updating session fields: {e}")
            raise
