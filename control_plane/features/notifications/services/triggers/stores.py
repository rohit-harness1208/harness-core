"""Trigger candidate and notification-history lookups, one transaction each.

Copied from ``processors/notification_trigger_processors/repositories.py``: the
old ``TriggerCandidateRepository`` / ``NotificationHistoryRepository`` opened
their own session per query and are used by the triggers and the trigger job
under those names. Here each method opens one ``async_transaction()`` and asks
the session-bound repository in ``repositories/triggers.py`` (same SQL).
``count_trigger_events_for_cadence`` is unchanged.
"""

from __future__ import annotations

from datetime import datetime

from control_plane.database.engine import async_transaction
from control_plane.features.notifications.repositories import triggers as repo
from control_plane.features.notifications.repositories.triggers import (
    TRIGGER_EVENT_IDS,
    PersonaCandidate,
    TriggerCandidate,
)
from control_plane.features.notifications.services.triggers.utils import (
    window_for_cadence,
)


class TriggerCandidateRepository:
    """Read-only candidate lookups for notification triggers."""

    async def list_active_candidates(self, tenant_name: str) -> list[TriggerCandidate]:
        async with async_transaction() as session:
            return await repo.TriggerCandidateRepository(
                session
            ).list_active_candidates(tenant_name)

    async def list_persona_candidates(
        self, tenant_name: str, persona: str = "tam"
    ) -> list[TriggerCandidate]:
        async with async_transaction() as session:
            return await repo.TriggerCandidateRepository(
                session
            ).list_persona_candidates(tenant_name, persona)

    async def list_dev_test_candidates(
        self, tenant_name: str
    ) -> list[PersonaCandidate]:
        """Return a fixed set of users for dev testing, no persona/status filtering."""
        async with async_transaction() as session:
            return await repo.TriggerCandidateRepository(
                session
            ).list_dev_test_candidates(tenant_name)


class NotificationHistoryRepository:
    """Query previously emitted notifications for idempotency."""

    async def has_event_in_window(
        self,
        user_id: str,
        event_id: str,
        start: datetime,
        end: datetime,
    ) -> bool:
        async with async_transaction() as session:
            return await repo.NotificationHistoryRepository(
                session
            ).has_event_in_window(user_id, event_id, start, end)

    async def count_events_in_window(
        self,
        user_id: str,
        event_ids: frozenset[str] | set[str],
        start: datetime,
        end: datetime,
    ) -> int:
        async with async_transaction() as session:
            return await repo.NotificationHistoryRepository(
                session
            ).count_events_in_window(user_id, event_ids, start, end)

    async def count_trigger_events_for_cadence(
        self,
        user_id: str,
        reference_time: datetime,
        timezone_name: str,
        cadence: str,
        event_ids: frozenset[str] | set[str] = TRIGGER_EVENT_IDS,
    ) -> int:
        start, end = window_for_cadence(reference_time, timezone_name, cadence)
        return await self.count_events_in_window(user_id, event_ids, start, end)


__all__ = [
    "TRIGGER_EVENT_IDS",
    "NotificationHistoryRepository",
    "PersonaCandidate",
    "TriggerCandidate",
    "TriggerCandidateRepository",
]
