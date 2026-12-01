"""
Business logic for partial session updates.
Currently supports updating conversationSummary only.
After a successful summary update, the v1 "Agree and Submit" path triggers
feature extraction via the EOC SQS queue — but ONLY when CRM v2 is not enabled
for the tenant. When CRM v2 is on, its own post-submit workflow triggers
extraction (see post_submit_crm_workflow.on_submitted); enqueuing here too would
double-extract.

Copied from ``session/services/session_update_service.py``. Changes: repository
calls go through ``SessionRepository`` in one transaction each (module-level
helpers keep the old aliases' names); ``TENANT_NAME`` and the end-of-call
queue URL come from Settings (``deployment.tenant_name``,
``events.end_of_call_queue_url``; like every optional setting, a blank or
``not-provided`` URL counts as unset); HCP-name helpers are this feature's copy.
"""

from datetime import datetime, timezone
from typing import List, Optional

from libs.aws.sqs import get_sqs_client
from libs.data_models.session.submission_status import (
    PROCESSING,
    UNSUBMITTED,
    effective_submission_status,
)
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.database.engine import async_transaction
from control_plane.features.conversations.domain.hcp_names import apply_name_edits
from control_plane.features.conversations.repositories.sessions import (
    SessionRepository,
)

logger = get_logger(__name__)


def feature_extraction_exists(session_id: str) -> bool:
    """Whether a feature extraction row exists (analytics owns the table).
    Imported when called: analytics reads conversations."""
    from control_plane.features.analytics import Analytics

    return Analytics.feature_extraction_exists(session_id)


async def session_repo_get_async(session_id: str) -> dict | None:
    async with async_transaction() as db:
        return await SessionRepository(db).get_by_session_id_async(session_id)


async def session_repo_set_submission_status_async(
    session_id: str, status: str
) -> bool:
    """Never raises, as before: a failure to open or commit the transaction is
    logged the same way the old function logged a failed write."""
    try:
        async with async_transaction() as db:
            return await SessionRepository(db).set_submission_status_async(
                session_id, status
            )
    except Exception as e:
        logger.warning(
            "failed to set submission_status=%s for session=%s: %s",
            status,
            session_id,
            e,
        )
        return False


async def session_repo_update_api_fields_async(
    session_id: str, api_fields: dict
) -> bool:
    async with async_transaction() as db:
        return await SessionRepository(db).update_with_api_fields_async(
            session_id, api_fields
        )


class SessionUpdateService:
    @staticmethod
    async def update_conversation_summary(
        session_id: str,
        user_id: str,
        conversation_summary: str,
        hcp: Optional[List[str]] = None,
        account: Optional[List[str]] = None,
    ) -> dict:
        """
        Update the conversationSummary field of a session.

        Optionally also write edited HCP / account names back onto the session's
        stored ``hcps`` items. Names are matched positionally against the deduped
        lists surfaced on GET; a length mismatch skips that array (logged, not
        an error). Only the session owner may update the summary. Raises
        Exception if session not found, deleted, or access denied.
        """
        session_data = await session_repo_get_async(session_id)
        if not session_data:
            raise Exception(f"Session {session_id} not found")

        if session_data.get("deletedAt"):
            raise Exception(f"Session {session_id} has been deleted")

        if session_data.get("userId") != user_id:
            raise Exception("Access denied to this session")

        status = effective_submission_status(
            session_data.get("submissionStatus"),
            session_data.get("submissionStatusUpdatedAt"),
            feature_extraction_exists(session_id),
        )
        if status != UNSUBMITTED:
            raise Exception(
                "Conversation summary can no longer be edited: this call has already been submitted"
            )

        current_time = int(datetime.now(timezone.utc).timestamp() * 1000)

        api_fields = {
            "conversationSummary": conversation_summary,
            "updatedAt": current_time,
        }

        # Apply edited HCP / account names onto the stored hcps items, if any
        # were supplied. Tenant-agnostic: only rewrites the name fields. A
        # length mismatch on one array is logged and that array skipped; any
        # successfully-applied array is still persisted.
        if hcp is not None or account is not None:
            updated_hcps, warnings = apply_name_edits(
                session_data.get("hcps"),
                hcp_names=hcp,
                account_names=account,
            )
            for warning in warnings:
                logger.warning(
                    f"[session_update] session={session_id} name edit skipped: "
                    f"{warning}"
                )
            if isinstance(updated_hcps, list):
                api_fields["hcps"] = updated_hcps

        await session_repo_update_api_fields_async(session_id, api_fields)

        logger.info(
            f"[session_update] conversation summary updated for session={session_id}"
        )

        # The REP this session belongs to (whose persona the CRM-v2 gate must be
        # evaluated against) — providerUserId when an admin submits on a rep's
        # behalf, else the session's own userId.
        rep_id = session_data.get("providerUserId") or session_data.get("userId") or ""
        await SessionUpdateService._maybe_trigger_feature_extraction(session_id, rep_id)

        return {
            "message": "Conversation summary updated successfully",
            "session_id": session_id,
        }

    @staticmethod
    async def _maybe_trigger_feature_extraction(
        session_id: str, rep_id: str = ""
    ) -> None:
        """Enqueue feature extraction for the v1 "Agree and Submit" flow, but
        ONLY when CRM v2 is NOT enabled for the REP whose session this is.

        The gate is evaluated against the REP's persona (``is_crm_v2_enabled``),
        NOT the tenant-level flag (``is_crm_v2_enabled_for_tenant``): CRM v2 can
        be rolled out per-persona, so a rep on a persona WITHOUT v2 still relies
        on this v1 PATCH as their only submit path — even when the tenant flag is
        "enabled" and even when an admin (who'd bypass the persona condition) is
        the one clicking submit. Using the tenant/admin check here would wrongly
        skip extraction for those reps. When v2 IS on for the rep, CRM v2's own
        post-submit trigger (post_submit_crm_workflow.on_submitted) drives
        extraction, so enqueuing here too would extract twice.

        Best-effort: a queue/CRM-check failure is logged and never raised into
        the update flow (the summary is already saved). The one exception is a
        failed ``processing`` write, which raises instead of sending."""
        from control_plane.tenancy import session_flags, tenant_key

        # The data tenant: the flag rows and the queued message (its consumer's
        # pack lookup by it picks this deployment's own pack; same format).
        tenant_id = tenant_key()
        try:
            # Persona-aware: resolves the rep's persona from rep_id via the
            # tenant seeder. An empty rep_id evaluates the tenant-wide answer
            # (no persona match), which is the correct conservative fallback.
            crm_v2_on = await session_flags.is_crm_v2_enabled(tenant_id, rep_id)
        except Exception as e:
            # Match tenant.py's fail-closed stance: treat as NOT-CRM on error,
            # so a transient check failure doesn't strand extraction for the
            # (non-CRM) case this path exists to serve.
            logger.warning(
                "[session_update] CRM v2 check failed for session=%s; treating as "
                "non-CRM and enqueueing extraction: %s",
                session_id,
                e,
            )
            crm_v2_on = False

        if crm_v2_on:
            logger.info(
                "[session_update] CRM v2 enabled — feature extraction is triggered "
                "by the CRM submit workflow, not this PATCH (session=%s)",
                session_id,
            )
            return

        eoc_queue_url = get_settings().events.end_of_call_queue_url
        if not eoc_queue_url:
            logger.warning(
                "[session_update] AWS_SQS_VAPI_END_OF_WEBHOOK_QUEUE_URL not set — "
                "skipping feature extraction trigger for session=%s",
                session_id,
            )
            return
        # Written before the send so a fast processor's final status can't be
        # overwritten by this one. Without it the summary stays unlocked and a
        # resubmit would queue a second extraction, so don't send.
        if not await session_repo_set_submission_status_async(session_id, PROCESSING):
            raise Exception(
                "Could not start the submission for this call. Please try again."
            )
        try:
            sqs = get_sqs_client()
            await sqs.send_message(
                queue_url=eoc_queue_url,
                message_body={
                    "message_type": "feature_extraction_only",
                    "session_id": session_id,
                    "tenant_id": tenant_id,
                },
            )
            logger.info(
                "[session_update] feature extraction triggered via SQS for session=%s",
                session_id,
            )
        except Exception as sqs_err:
            logger.warning(
                "[session_update] failed to trigger feature extraction via SQS for "
                "session=%s: %s",
                session_id,
                sqs_err,
            )
            await session_repo_set_submission_status_async(session_id, UNSUBMITTED)
