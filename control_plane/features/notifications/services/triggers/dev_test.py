"""Copied from ``processors/notification_trigger_processors/triggers/dev_test_trigger.py``. Changes: the
tenant fallback is the deployment's data tenant (``tenant_key()``).
"""

# NOTE: This entire file is for dev/QA testing purposes only and is meant to be removed later.
from __future__ import annotations

from libs.data_models.notification.notification_trigger_models import TriggerJobMessage
from libs.logging.logging import get_logger

from control_plane.features.notifications.services.triggers.base import (
    BaseTrigger,
    NotificationIntent,
)
from control_plane.features.notifications.services.triggers.stores import (
    NotificationHistoryRepository,
    TriggerCandidateRepository,
)
from control_plane.features.notifications.services.triggers.utils import (
    build_trigger_references,
    ensure_utc,
)
from control_plane.tenancy import tenant_key

logger = get_logger(__name__)


class DevTestTrigger(BaseTrigger):
    """Minimal trigger that sends notifications to a hardcoded set of test users.

    NOTE: Testing-only trigger — meant to be removed after dev validation.
    """

    trigger_type = "dev_test"

    def __init__(
        self,
        candidate_repository: TriggerCandidateRepository,
        history_repository: NotificationHistoryRepository,
    ):
        self.candidate_repository = candidate_repository
        self.history_repository = history_repository

    async def evaluate(self, request: TriggerJobMessage) -> list[NotificationIntent]:
        fired_at = ensure_utc(request.fired_at)
        tenant_name = (request.tenant_name or tenant_key()).strip()

        candidates = await self.candidate_repository.list_dev_test_candidates(
            tenant_name=tenant_name,
        )

        logger.info(
            "DevTestTrigger: found %d test candidates for tenant=%s",
            len(candidates),
            tenant_name,
        )

        intents: list[NotificationIntent] = []
        for candidate in candidates:
            dedupe_key = f"{request.notification.event_id}:{candidate.user_id}:{fired_at.isoformat()}"
            references = build_trigger_references(
                request.notification.references,
                schedule_id=request.schedule_id,
                trigger_type=request.trigger_type,
                fired_at=fired_at,
                dedupe_key=dedupe_key,
                extras={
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
