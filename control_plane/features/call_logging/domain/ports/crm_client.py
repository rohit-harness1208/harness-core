"""CrmClientPort — transport seam (implemented by the Crm client adapter).

Copied from ``integrations/v2/domain/ports/crm_client.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from abc import ABC, abstractmethod


class CrmClientPort(ABC):
    """Raw CRM transport the use-cases depend on (no vendor specifics)."""

    @abstractmethod
    async def submit_composite(self, composite: dict) -> dict:
        """POST a composite payload; return the normalized response + summary."""

    @abstractmethod
    async def query(self, soql: str) -> list[dict]:
        """Run a read query; return records."""

    @abstractmethod
    async def picklist_values(
        self, object_type: str, record_type_id: str, field: str
    ) -> dict:
        """UI-API picklist values for a field on a record type (raw response)."""

    async def get_record(self, object_type: str, record_id: str) -> dict:
        """Fetch a single record as persisted in the CRM (its live field values) —
        used to log the actual saved record, not just the write acknowledgement.
        Non-abstract (best-effort, default unimplemented) so other impls needn't
        define it; the caller treats a raised/failed call as best-effort."""
        raise NotImplementedError
