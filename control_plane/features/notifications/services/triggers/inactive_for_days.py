"""Copied from ``processors/notification_trigger_processors/triggers/inactive_for_days.py``. Changes: the
tenant fallback is the deployment's data tenant (``tenant_key()``).
"""

from __future__ import annotations

from libs.data_models.notification.notification_trigger_models import TriggerJobMessage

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
    business_day_cutoff,
    ensure_utc,
    resolve_timezone,
    window_for_cadence,
)
from control_plane.tenancy import tenant_key


class InactiveForDaysTrigger(BaseTrigger):
    trigger_type = "inactive_for_days"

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
        fired_at = ensure_utc(request.fired_at)
        tenant_name = (request.tenant_name or tenant_key()).strip()
        inactive_days = int(request.params.get("inactive_days", 2))
        local_fired_at = fired_at.astimezone(resolve_timezone(request.timezone))
        if local_fired_at.weekday() not in {2, 3, 4}:
            return []

        cutoff = business_day_cutoff(fired_at, request.timezone, inactive_days)
        week_start, week_end = window_for_cadence(
            fired_at,
            request.timezone,
            "iso_week",
        )

        candidates = await self.candidate_repository.list_active_candidates(tenant_name)

        intents: list[NotificationIntent] = []
        for candidate in candidates:
            last_session_at = (
                ensure_utc(candidate.last_session_at)
                if candidate.last_session_at
                else None
            )
            if last_session_at and last_session_at >= cutoff:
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
                week_start,
                week_end,
            ):
                continue

            dedupe_key = f"{request.notification.event_id}:{candidate.user_id}:{week_start.date().isoformat()}"
            references = build_trigger_references(
                request.notification.references,
                schedule_id=request.schedule_id,
                trigger_type=request.trigger_type,
                fired_at=fired_at,
                dedupe_key=dedupe_key,
                extras={
                    "inactive_days": inactive_days,
                    "inactive_cutoff_at": cutoff.isoformat(),
                    "last_session_at": (
                        last_session_at.isoformat() if last_session_at else None
                    ),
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

        return intents
