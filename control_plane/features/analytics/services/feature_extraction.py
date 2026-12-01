"""
Feature-extraction-only processor.

Called when a user manually edits the conversation summary via the PATCH API.
Reconstructs feature_ctx from the DB and re-runs Stage 4b without re-running
the full end-of-call pipeline (Stages 1-3).

Copied from ``processors/vapi_processors/feature_extraction_processor.py``.
Changes: the session and run reads and the submission-status write go through
``Conversations`` (same queries, one transaction each, as each old function
opened its own session); the "extraction exists" check is this feature's
``FeatureExtractionRepository``. The extraction itself is still the client's
workflow provider (old client code, phase 10). The module-level names are the
old ones, so the logic below is unchanged.
"""

from libs.data_models.session.submission_status import SUBMITTED, UNSUBMITTED
from libs.logging.logging import get_logger
from libs.sentry import add_breadcrumb, capture_exception

from control_plane.database.engine import transaction
from control_plane.features.analytics.repositories.feature_extractions import (
    FeatureExtractionRepository,
)
from control_plane.features.conversations import Conversations, SessionWorkflow
from control_plane.tenancy import client_extensions

logger = get_logger(__name__)


def feature_extraction_exists(session_id: str) -> bool:
    with transaction() as db:
        return FeatureExtractionRepository(db).exists_for_session(session_id)


def session_repo_get(session_id: str) -> dict | None:
    return Conversations().get_session_row_sync(session_id)


def list_by_session_id(session_id: str) -> list:
    return Conversations().list_runs(session_id)


async def session_repo_set_submission_status_async(session_id: str, status: str):
    return await Conversations().set_submission_status(session_id, status)


async def process_feature_extraction_only(session_id: str, tenant_id: str) -> None:
    """
    Re-run feature extraction (Stage 4b) for a session after a manual summary edit.

    Loads session + run data from DB, reconstructs feature_ctx, then calls
    workflow.run_post_save_feature_extraction.
    """
    logger.info(
        f"[feature_extraction_only] Starting for session={session_id} tenant={tenant_id}"
    )

    add_breadcrumb(
        message=f"Feature extraction only triggered for session {session_id}",
        category="feature_extraction",
        level="info",
        data={"session_id": session_id, "tenant_id": tenant_id},
    )

    try:
        # Load session from DB
        session_data = session_repo_get(session_id)
        if not session_data:
            logger.warning(
                f"[feature_extraction_only] Session {session_id} not found — skipping"
            )
            return

        if session_data.get("deletedAt"):
            logger.warning(
                f"[feature_extraction_only] Session {session_id} is deleted — skipping"
            )
            return

        # Get latest run for transcript
        runs = list_by_session_id(session_id)
        run_id = None
        transcript = []
        raw_transcript = ""
        if runs:
            latest_run = runs[-1]  # list_by_session_id returns asc order
            run_id = latest_run.get("runId")
            run_data = latest_run.get("data") or {}
            transcript = run_data.get("messages", [])
            raw_transcript = run_data.get("plaintext_transcript", "")

        # Reconstruct feature_ctx from stored session data.
        #
        # ``promptVariant`` and ``brands`` were added to feed the ClientA
        # cross-sleeve heme/lung routing fix: the ClientA feature-extraction
        # router uses ``prompt_variant`` to pick the sleeve (heme/lung/
        # bladder) and ``brands`` to pick the heme bucket
        # (tecdara/tecmono/tal/carvykti) for the actual brand discussed.
        # Both are persisted on the ``sessions`` row by the ClientA summary
        # path; for tenants that don't write them they'll be ``None`` /
        # ``[]`` and the router falls through to its legacy fallbacks.
        feature_ctx = {
            "tam_user_id": session_data.get("providerUserId"),
            "user_id": session_data.get("userId"),
            "tenant_id": tenant_id,
            "raw_transcript": raw_transcript,  # plaintext_transcript stored in run data
            "transcript": transcript,
            "conversation_summary": session_data.get("conversationSummary"),
            "hcps_data": session_data.get("hcps") or [],
            "mode_of_interaction": session_data.get("modeOfInteraction"),
            "meeting_duration_minutes": session_data.get("meetingDurationMinutes")
            or session_data.get("meeting_duration_minutes"),
            "compliance_flags": session_data.get("complianceFlags") or {},
            "compliance_violations": session_data.get("complianceViolations"),
            "phrases_to_redact": session_data.get("phrasesToRedact") or [],
            "prompt_variant": session_data.get("promptVariant"),
            "brands": session_data.get("brands") or [],
        }

        workflow = client_extensions(tenant_id).get(SessionWorkflow)
        await workflow.run_post_save_feature_extraction(session_id, run_id, feature_ctx)

        # The extraction swallows its own per-brand failures and skips, so the
        # written rows are the only reliable success signal — except for tenants
        # on the base no-op, which never write rows: finishing is the success.
        has_extraction = (
            getattr(workflow.run_post_save_feature_extraction, "__func__", None)
            is not SessionWorkflow.run_post_save_feature_extraction
        )
        extracted = not has_extraction or feature_extraction_exists(session_id)
        await session_repo_set_submission_status_async(
            session_id, SUBMITTED if extracted else UNSUBMITTED
        )

        # Run the tenant's optional second-pass compliance judge over the
        # redacted PCFE transcript that feature extraction just wrote.
        # Sequential — keeps the pipeline ordered and easy to reason about.
        # No-op for tenants that have not overridden this hook
        # Never raises out: the implementation swallows internally so a
        # compliance failure cannot break the PATCH response.
        await workflow.run_post_save_compliance_review(session_id, run_id)

        logger.info(
            f"[feature_extraction_only] Completed for session={session_id} run={run_id}"
        )

    except Exception as e:
        logger.error(f"[feature_extraction_only] Failed for session={session_id}: {e}")
        # A timeout is re-raised to SQS for a retry, so it stays "processing"
        # (bounded by STALE_PROCESSING_MS if every retry times out). Rows
        # written before the error still read as submitted.
        if not isinstance(e, TimeoutError):
            await session_repo_set_submission_status_async(session_id, UNSUBMITTED)
        capture_exception(
            e,
            tags={
                "component": "feature_extraction_processor",
                "function": "process_feature_extraction_only",
                "session_id": session_id,
            },
            extra={"error_message": str(e), "session_id": session_id},
        )
        raise
