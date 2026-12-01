"""The CRM socket: what every CRM plug can do, and the shapes it returns.

Transport only. Which records to write, when, and what a result means for the
call log are decided by the caller.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CompositeResult:
    """Outcome of one composite (batch) write, split by sub-request."""

    succeeded: tuple[dict, ...] = ()
    failed: tuple[dict, ...] = ()

    @property
    def total(self) -> int:
        return len(self.succeeded) + len(self.failed)

    @property
    def all_succeeded(self) -> bool:
        return bool(self.succeeded) and not self.failed


@dataclass(frozen=True)
class PicklistValue:
    value: str
    label: str
    # Indices into Picklist.controller_values this value is valid for.
    valid_for: tuple[int, ...] = ()


@dataclass(frozen=True)
class Picklist:
    """Picklist values for one field on one record type."""

    values: tuple[PicklistValue, ...] = ()
    # Controlling field value -> index, for dependent picklists.
    controller_values: dict[str, int] = field(default_factory=dict)


class CrmConnector(ABC):
    """One authenticated connection to a CRM org."""

    @abstractmethod
    async def submit_composite(self, composite: dict) -> CompositeResult:
        """Send a composite payload and report each sub-request's outcome."""

    @abstractmethod
    async def query(self, query: str) -> list[dict]:
        """Run a read query and return every matching record."""

    @abstractmethod
    async def picklist_values(
        self, object_type: str, record_type_id: str, field: str
    ) -> Picklist:
        """Picklist values for a field on a record type."""

    @abstractmethod
    async def get_record(self, object_type: str, record_id: str) -> dict:
        """One record as stored in the CRM."""
