"""SaveDraft — the "Save" action: a SOFT save, distinct from SubmitPostCall.

Persists the rep's current form values so they can resume later. Whether it
ALSO writes anything to the CRM depends entirely on the tenant's
``CrmProviderPort.draft_mode()``:

  - "local"         — our own DB only. Never touches the CRM, for either an
                       unplanned call (no CRM record exists yet) or a planned
                       one (an existing Planned/Saved Call2 the rep is filling
                       in — Save must not mutate it early). This is one client's mode today.
  - "local_and_crm" — ALSO writes a real CRM draft, by delegating straight to
                       SubmitPostCall with status="Saved_vod" — identical to
                       the long-standing pre-existing "Save" behavior, kept
                       available for any tenant that doesn't override
                       draft_mode() (the port's own default).

Local-only persistence is careful to never disturb the session's existing
crm_call_records row beyond merging a ``draft`` key into ``crm_metadata``
(JSON-merged at the DB layer — record_ids/crm_status/s3 keys already there
are untouched) and never sets ``external_call_id`` (reserved for a real CRM
outcome) or ``status`` on a row that already has one (COALESCE keeps it) — a
brand new row (first-ever local save for this session) is stamped ``DRAFT`` so
it has SOME status rather than none.

Copied from ``integrations/v2/application/save_draft.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

import asyncio
from datetime import datetime, timezone
from typing import Callable

from libs.logging.logging import get_logger

from control_plane.features.call_logging.domain.models.call_log import CrmCallStatus
from control_plane.features.call_logging.domain.models.submit import SubmitResult
from control_plane.features.call_logging.domain.ports.crm_provider import (
    CrmProviderPort,
)
from control_plane.features.call_logging.services.adapters.crm_call_s3_logger import (
    CrmCallS3Logger,
)
from control_plane.features.call_logging.services.submit_post_call import SubmitPostCall

logger = get_logger(__name__)


class SaveDraft:
    def __init__(
        self,
        provider: CrmProviderPort,
        submit_post_call: SubmitPostCall,
        repo=None,
        s3_logger_factory: Callable[[str, str], CrmCallS3Logger] | None = None,
    ):
        self._provider = provider
        self._submit_post_call = submit_post_call
        if repo is None:
            from control_plane.features.call_logging.services.stores import (
                crm_call_records as repo,
            )
        self._repo = repo
        self._s3_logger_factory = s3_logger_factory or (
            lambda session_id, provider_name: CrmCallS3Logger(
                session_id, provider=provider_name
            )
        )

    async def execute(
        self, tenant: str, persona: str, form_values: dict, context: dict
    ) -> SubmitResult:
        if self._provider.draft_mode() == "local_and_crm":
            # Reuse the CRM-write pipeline verbatim — Saved_vod, not Submitted_vod —
            # exactly what the old two-button "Save" did for every tenant before
            # draft_mode() existed.
            return await self._submit_post_call.execute(
                tenant,
                persona,
                form_values,
                {**(context or {}), "status": "Saved_vod"},
            )
        return await self._save_local(tenant, context or {}, form_values)

    async def _save_local(
        self, tenant: str, context: dict, form_values: dict
    ) -> SubmitResult:
        session_id = context.get("session_id")
        if not session_id:
            return SubmitResult(success=False, message="Missing session_id.")
        provider_name = self._provider.call_log_provider()
        try:
            await asyncio.to_thread(
                self._save_local_sync,
                tenant,
                provider_name,
                session_id,
                form_values,
                context,
            )
        except Exception as e:  # never block the rep on a logging/DB hiccup
            logger.warning("[save_draft] local save failed for %s: %s", session_id, e)
            return SubmitResult(success=False, message="Could not save the draft.")
        return SubmitResult(
            success=True, message="Draft saved.", status=CrmCallStatus.DRAFT
        )

    def _save_local_sync(
        self,
        tenant: str,
        provider_name: str,
        session_id: str,
        form_values: dict,
        context: dict,
    ) -> None:
        existing = self._repo.find_existing_call(
            session_id=session_id, tenant=tenant, provider=provider_name
        )
        fields: dict = {
            "crm_metadata": {
                "draft": {
                    "form_values": form_values,
                    "saved_at": datetime.now(timezone.utc).isoformat(),
                }
            }
        }
        if existing is None:
            # First-ever local save for this session — an existing row's status
            # (SAVED/SUBMITTED/PLANNED/…) is left alone otherwise (status is
            # deliberately omitted from `fields`; COALESCE keeps whatever's there).
            fields["status"] = CrmCallStatus.DRAFT
        self._repo.upsert_outbound(tenant, provider_name, session_id, fields)
        # Best-effort S3 copy of the raw FE request, for tracing — same layout as
        # SubmitPostCall's frontend_request logging. A local draft never builds a
        # composite/payload (no CRM write happens), so this is the only trace of
        # what the rep's browser actually sent for a Save. Never blocks the save
        # itself (form_values is already durably in crm_metadata.draft above).
        try:
            s3 = self._s3_logger_factory(session_id, provider_name)
            s3.log_request(
                None, None, frontend_request={"values": form_values, "context": context}
            )
        except Exception as e:
            logger.warning(
                "[save_draft] S3 frontend_request log failed for %s: %s",
                session_id,
                e,
            )
