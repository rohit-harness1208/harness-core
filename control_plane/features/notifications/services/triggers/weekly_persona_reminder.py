"""Copied from ``processors/notification_trigger_processors/triggers/weekly_persona_reminder.py``. Changes: the
tenant fallback is the deployment's data tenant (``tenant_key()``).
"""

from __future__ import annotations

import time
from datetime import datetime

from libs.data_models.notification.notification_trigger_models import TriggerJobMessage
from libs.logging.logging import get_logger

from control_plane.features.notifications.services.triggers.base import (
    BaseTrigger,
    NotificationIntent,
)
from control_plane.features.notifications.services.triggers.preferences import (
    TriggerPreferenceProvider,
)
from control_plane.features.notifications.services.triggers.stores import (
    NotificationHistoryRepository,
    TriggerCandidateRepository,
)
from control_plane.features.notifications.services.triggers.utils import (
    build_trigger_references,
    ensure_utc,
    window_for_cadence,
)
from control_plane.tenancy import tenant_key

logger = get_logger(__name__)


class WeeklyPersonaReminderTrigger(BaseTrigger):
    trigger_type = "weekly_persona_reminder"

    def __init__(
        self,
        candidate_repository: TriggerCandidateRepository,
        history_repository: NotificationHistoryRepository,
        preference_provider: TriggerPreferenceProvider,
    ):
        self.candidate_repository = candidate_repository
        self.history_repository = history_repository
        self.preference_provider = preference_provider

    async def evaluate(self, request: TriggerJobMessage) -> list[NotificationIntent]:
        # DEBUG: time the serial fan-out to compare against the 300s trigger-queue
        # visibility timeout. Use monotonic clock for wall-clock duration. Logs only.
        _eval_start = time.monotonic()
        logger.info(
            "weekly_persona_reminder.evaluate start: event_id=%s, trigger_type=%s",
            request.notification.event_id,
            request.trigger_type,
        )
        fired_at = ensure_utc(request.fired_at)
        tenant_name = (request.tenant_name or tenant_key()).strip()
        provider_user_ids = self._normalize_provider_user_ids(request.params)
        window_start, window_end = self._dedupe_window(
            fired_at,
            request.timezone,
            str(request.params.get("cadence", "iso_week")),
        )

        candidates = await self.candidate_repository.list_active_candidates(tenant_name)

        intents: list[NotificationIntent] = []
        for candidate in candidates:
            if (
                provider_user_ids
                and candidate.provider_user_id.lower() not in provider_user_ids
            ):
                continue
            if not await self.preference_provider.is_enabled(
                candidate.user_id,
                request.preference_key,
                candidate.email_id,
                {
                    "provider_user_id": candidate.provider_user_id,
                    "tenant_name": tenant_name,
                },
            ):
                continue
            if await self.history_repository.has_event_in_window(
                candidate.user_id,
                request.notification.event_id,
                window_start,
                window_end,
            ):
                continue

            dedupe_key = f"{request.notification.event_id}:{candidate.user_id}:{window_start.date().isoformat()}"
            references = build_trigger_references(
                request.notification.references,
                schedule_id=request.schedule_id,
                trigger_type=request.trigger_type,
                fired_at=fired_at,
                dedupe_key=dedupe_key,
                extras={
                    "window_start": window_start.isoformat(),
                    "window_end": window_end.isoformat(),
                    "provider_user_id": candidate.provider_user_id,
                },
            )
            intents.append(
                NotificationIntent(
                    user_id=candidate.user_id,
                    event_id=request.notification.event_id,
                    references=references,
                )
            )

        # DEBUG: total fan-out duration + candidate count from list_active_candidates.
        logger.info(
            "weekly_persona_reminder.evaluate complete: candidate_count=%d, duration_s=%.3f",
            len(candidates),
            time.monotonic() - _eval_start,
        )

        return intents

    @staticmethod
    def _dedupe_window(
        fired_at: datetime,
        timezone_name: str,
        cadence: str,
    ) -> tuple[datetime, datetime]:
        return window_for_cadence(fired_at, timezone_name, cadence)

    @staticmethod
    def _normalize_provider_user_ids(params: dict) -> set[str]:
        provider_user_ids = params.get("provider_user_ids") or []
        provider_user_id = params.get("provider_user_id")
        if provider_user_id:
            provider_user_ids = [*provider_user_ids, provider_user_id]

        return {
            str(provider_user_id).strip().lower()
            for provider_user_id in provider_user_ids
            if str(provider_user_id).strip()
        }
