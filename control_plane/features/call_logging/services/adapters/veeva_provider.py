"""CrmProviderAdapter — CrmProviderPort over the crm_v2 SDK registry.

Resolves the tenant's provider (keyed on tenant) and delegates composite build +
catalog to it. Constructed per-tenant with a registry (from
``activate.build_default_registry()``).

Copied from ``integrations/v2/adapters/crm/provider_adapter.py``. Changes:
imports point at this feature's copies (and connectors' recorded copies);
nothing else changed.
"""

from typing import Any

from control_plane.features.call_logging.domain.ports.crm_provider import (
    CrmProviderPort,
)
from control_plane.features.call_logging.services.crm_v2_pack import crm_v2_pack


class CrmProviderAdapter(CrmProviderPort):
    def __init__(self, tenant: str, registry):
        self._tenant = (tenant or "").strip().lower()
        self._registry = registry

    def _provider(self):
        return self._registry.resolve(self._tenant)

    def _tenant_module(self):
        return crm_v2_pack(self._tenant).hooks()

    def build_request(self, form_values: dict, context: dict) -> Any:
        # Request mapping is tenant-owned (knows the form field ids + request subtype).
        return self._tenant_module().build_request(form_values, context)

    async def enrich_request(self, request: Any, client: Any, context: dict) -> Any:
        # Enrichment is tenant-owned (address/owner/record-type/credentials fetches).
        hook = getattr(self._tenant_module(), "enrich_request", None)
        if hook is None:
            return request
        return await hook(request, client, context)

    def build_write_payload(self, composite: dict, meta: dict, envelope: str) -> dict:
        # Wire-payload shaping is tenant-owned (the write broker + body shape differ
        # per tenant — e.g. ClientA's ExternalWriter "signal" envelope).
        hook = getattr(self._tenant_module(), "build_write_payload", None)
        if hook is None:
            return composite
        return hook(composite, meta, envelope)

    async def validate_request(self, request: Any, client: Any, context: dict) -> list:
        # Submit-time validation is tenant-owned (territory/HCO rules are the tenant's).
        hook = getattr(self._tenant_module(), "validate_request", None)
        if hook is None:
            return []
        return await hook(request, client, context)

    def dedup_specs(self) -> tuple[tuple[str, str], ...]:
        hook = getattr(self._tenant_module(), "dedup_specs", None)
        return hook() if hook else ()

    def build_call_log_entry(
        self,
        composite: dict,
        payload: dict,
        meta: dict,
        context: dict,
        frontend_request: dict | None = None,
    ) -> Any:
        # Mapping composite/payload → CallLogEntry is tenant-owned (it reads CRM
        # field names). Default None → the use-case skips call-logging.
        hook = getattr(self._tenant_module(), "build_call_log_entry", None)
        if hook is None:
            return None
        return hook(
            composite, payload, meta, context, frontend_request=frontend_request
        )

    def build_composite(
        self,
        request: Any,
        persona: str,
        discussed_brands: list[str],
        api_version: str,
    ) -> dict:
        return self._provider().build_post_call_composite(
            request, persona, discussed_brands, api_version
        )

    def edit_graph_soql(
        self, session_id: str, external_call_id: str | None = None
    ) -> str | None:
        # SOQL for the live call graph of an existing session (parent + children with
        # ids + immutable fields), used to reconcile an edit against CRM. Matches by
        # our own Medforce stamp OR, when given, a confirmed external_call_id — so a
        # call linked from outside Harness (e.g. a rep-confirmed scheduled call, never
        # stamped by us) is still found. None → tenant has no read-back (edit
        # reconcile falls back to the stored id-map).
        try:
            reads = crm_v2_pack(self._tenant).reads()
        except ModuleNotFoundError:
            return None
        soql = getattr(reads, "existing_call_graph_soql", None)
        return soql(session_id, external_call_id) if soql else None

    def build_submit_flip(self, composite: dict, api_version: str) -> dict | None:
        # Step 2 of Save & Submit: the full call graph with each Call2 parent's status
        # flipped to Submitted_vod. Tenant-owned (Crm field names). None → tenant has
        # no two-step submit (single-write path).
        hook = getattr(self._tenant_module(), "build_submit_flip", None)
        return hook(composite, api_version) if hook else None

    def derive_call_type(
        self,
        has_hco: bool,
        hcp_count: int,
        has_products: bool,
        has_sample: bool = False,
    ) -> str:
        # Call-type engine is tenant-owned (the picklist values + rules are ClientA's).
        hook = getattr(self._tenant_module(), "derive_call_type", None)
        return hook(has_hco, hcp_count, has_products, has_sample) if hook else ""

    def has_dropped_sample(self, items_dropped: list[dict] | None) -> bool:
        # items_dropped's shape (grouped by section) is tenant-owned.
        hook = getattr(self._tenant_module(), "has_dropped_sample", None)
        return hook(items_dropped) if hook else False

    async def on_submitted(
        self, session_id: str, tenant: str, request=None, client=None
    ) -> None:
        # Fires after a successful Submitted_vod write. Tenant-owned and optional —
        # e.g. ClientA triggers feature extraction here (no v1 conversation-summary
        # edit step under CRM v2) and syncs the form-selected HCP/HCO ids into
        # session_extracts (resolving their clienta External_ID_vod__c from Crm via
        # ``client``). Default: no-op. ``request``/``client`` are passed only to
        # hooks that declare them, so older (session_id, tenant)-only hooks keep
        # working.
        hook = getattr(self._tenant_module(), "on_submitted", None)
        if hook is None:
            return
        try:
            import inspect

            params = inspect.signature(hook).parameters
        except (TypeError, ValueError):
            params = {}
        kwargs = {}
        if "request" in params:
            kwargs["request"] = request
        if "client" in params:
            kwargs["client"] = client
        await hook(session_id, tenant, **kwargs)

    def call_log_provider(self) -> str:
        hook = getattr(self._tenant_module(), "call_log_provider", None)
        return hook() if hook else "unknown"

    def draft_mode(self) -> str:
        # "local" (DB only) vs "local_and_crm" (also a real CRM draft write) —
        # tenant-owned since it depends on whether the CRM has a usable draft
        # status for this org. Default matches the port's own default.
        hook = getattr(self._tenant_module(), "draft_mode", None)
        return hook() if hook else "local_and_crm"
