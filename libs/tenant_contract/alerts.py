"""Abstract interface for tenant-specific Alerts source behavior.

Tenant-neutral: imports no tenant code. The concrete provider is resolved by
libs.tenant_contract.registry.get_alerts_source_provider(), following the
exact convention every other capability in this module uses (prompts,
notifications, smart_routing, ...).

Alerts are a live read only — there is no decision/sync capability anymore.
"""

from abc import ABC, abstractmethod

from libs.data_models.alerts.alert_poll_models import NormalizedAlert, PollPageResult


class AlertSourceProvider(ABC):
    """Tenant data layer for pulling + normalizing alerts from an external
    source (e.g. J&J's AIDA API)."""

    @abstractmethod
    async def poll_page(self, since, page: int, limit: int) -> PollPageResult:
        """Fetch one page of raw records created on/after `since`."""
        ...

    @abstractmethod
    def normalize(self, raw_record: dict) -> NormalizedAlert:
        """Map one raw source record into the canonical shape. Raise on a
        record that can't be mapped — callers skip it rather than fail the
        whole live read."""
        ...
