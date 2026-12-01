"""CrmProviderPort — tenant/persona composite build + catalog seam.

Implemented by the Crm provider adapter over the crm_v2 SDK. The product
layer never sees CRM field names — it hands facts in and gets a composite out.

Copied from ``integrations/v2/domain/ports/crm_provider.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from abc import ABC, abstractmethod
from typing import Any


class CrmProviderPort(ABC):
    @abstractmethod
    def build_request(self, form_values: dict, context: dict) -> Any:
        """Map submitted form values (by field id) → the tenant's CRM request."""

    @abstractmethod
    def build_composite(
        self,
        request: Any,
        persona: str,
        discussed_brands: list[str],
        api_version: str,
    ) -> dict:
        """Build the CRM composite payload for one post-call submission."""

    async def enrich_request(self, request: Any, client: Any, context: dict) -> Any:
        """Optionally fetch CRM detail (address, owner, record types, …) and fold it
        into the request before composite build. Default: no enrichment."""
        return request

    def build_write_payload(self, composite: dict, meta: dict, envelope: str) -> dict:
        """Shape the built composite into the tenant write-broker's wire payload
        (the broker + its body shape are tenant-specific). Default: the Salesforce
        composite unchanged (direct-to-SF path)."""
        return composite

    async def validate_request(self, request: Any, client: Any, context: dict) -> list:
        """Submit-time business-rule checks (tenant-owned). Returns a list of
        ``{check, status, message, detail, blocking}`` results. Default: none."""
        return []

    def derive_call_type(
        self,
        has_hco: bool,
        hcp_count: int,
        has_products: bool,
        has_sample: bool = False,
    ) -> str:
        """Tenant call-type engine: the call's shape → its Call Type. Default none.

        ``has_sample`` is optional (default False) — a tenant with no "with
        Sample" picklist variant can ignore it; one client uses it to keep a call
        that already has a dropped Sample from downgrading its Call Type."""
        return ""

    def has_dropped_sample(self, items_dropped: list[dict] | None) -> bool:
        """Whether the call's read-only, hydrated ``items_dropped`` (see
        hydrate.py) already includes a real Sample record — the ``has_sample``
        signal for ``derive_call_type``. Tenant-owned since ``items_dropped``'s
        shape is tenant-specific. Default False (no sample concept)."""
        return False

    def dedup_specs(self) -> tuple[tuple[str, str], ...]:
        """(sObject, external-id field) pairs to check before submit. Default: none."""
        return ()

    def build_call_log_entry(
        self,
        composite: dict,
        payload: dict,
        meta: dict,
        context: dict,
        frontend_request: dict | None = None,
    ) -> Any:
        """Map the built composite + transport payload → a neutral CallLogEntry
        (promoted columns + crm_metadata) for the call log. The ONLY place CRM field
        names appear on the write-log side. ``frontend_request`` is the raw
        {values, context} the FE sent us, as received, for tracing (logged
        verbatim to S3 alongside composite/payload — see CrmCallS3Logger). Default:
        None (no logging for the tenant)."""
        return None

    def call_log_provider(self) -> str:
        """The literal ``provider`` value CallLogEntry/crm_call_records rows are
        keyed by (e.g. ``"crm-salesforce"``) — needed by anything that must
        find/update the SAME row build_call_log_entry writes, without hardcoding
        a vendor string outside the tenant/adapter layer. Default: ``"unknown"``."""
        return "unknown"

    def draft_mode(self) -> str:
        """Where a "Save" (as opposed to "Submit") persists: ``"local"`` — our own
        DB only, the CRM is never touched — or ``"local_and_crm"`` — also writes a
        real CRM draft (e.g. Saved_vod), same as Submit but with a draft status.
        Tenant-owned because whether the CRM even has a usable "draft" status is a
        tenant/CRM fact, not a product decision. Default: ``"local_and_crm"``
        (today's long-standing behavior, unchanged for any tenant that doesn't
        override this)."""
        return "local_and_crm"
