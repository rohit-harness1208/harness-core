"""``CallLogging``: what the rest of Harness may ask this feature to do.

Each method hands off to the copied code with the same arguments, so answers and
errors are the old ones. The CRM routes reach the use cases through
``resolve_crm`` and the form helpers through ``crm_form`` (both exported by this
package); methods for other features are added in their phases.
"""

from __future__ import annotations

from typing import Any

from control_plane.features.call_logging.domain.models.call_log import CallLogEntry
from control_plane.features.call_logging.services import (
    lookup_existing_call as _lookup,
)
from control_plane.features.call_logging.services import (
    partner_calls as _partner_calls,
)
from control_plane.features.call_logging.services.adapters.crm_call_log_adapter import (
    CrmCallLogAdapter,
)
from control_plane.features.call_logging.services.crm_overview import (
    CrmOverviewService,
)
from control_plane.features.call_logging.services.factory import resolve_crm
from control_plane.features.call_logging.services.stores import (
    crm_call_records,
    external_crm_mappings,
)


class CallLogging:
    @staticmethod
    def check_write_timeout() -> float:
        """Parse ``CRM_WRITE_TIMEOUT_S`` now. The old API imported the CRM writer
        at startup, whose import ran ``float(os.getenv("CRM_WRITE_TIMEOUT_S",
        "90"))``, so a bad value stopped the API from starting (only the API)."""
        from control_plane.features.call_logging.services.adapters import (
            composite_writer,
        )

        return composite_writer._timeout_s()

    # ---------- for conversations ----------

    def lookup_existing_call(self, tenant: str, session_id: str) -> dict | None:
        """The session's CRM call row (outbound, or a confirmed planned call)."""
        return _lookup.lookup_existing_call(tenant, session_id)

    def find_best_status_by_external_call_id(
        self, tenant: str, external_call_id: str, provider: str | None = None
    ) -> str | None:
        return crm_call_records.find_best_status_by_external_call_id(
            tenant, external_call_id, provider
        )

    def find_logging_session_for_external_call_id(
        self, tenant: str, external_call_id: str, provider: str | None = None
    ) -> dict | None:
        return crm_call_records.find_logging_session_for_external_call_id(
            tenant, external_call_id, provider
        )

    def find_external_call_ids_for_sessions(
        self, tenant: str, session_ids: list[str], provider: str | None = None
    ) -> dict[str, str]:
        return crm_call_records.find_external_call_ids_for_sessions(
            tenant, session_ids, provider
        )

    def get_mapping_by_type_and_acme_id(
        self, entity_type: str, acme_id: str, *args: Any, **kwargs: Any
    ) -> dict | None:
        """An ``external_crm_mappings`` row as a dict (e.g. HCP/SITE names)."""
        return external_crm_mappings.get_mapping_by_type_and_acme_id(
            entity_type, acme_id, *args, **kwargs
        )

    # ---------- for field insights (live alignments) ----------

    def get_tam_territories(
        self, tam_provider_id: str, ctx: str | None, *args: Any, **kwargs: Any
    ) -> list[dict[str, Any]]:
        """A rep's CRM territories (``TAM_TERRITORY`` mappings)."""
        return external_crm_mappings.get_tam_territories(
            tam_provider_id, ctx, *args, **kwargs
        )

    def search_accounts_by_type_fuzzy(
        self, mapping_type: str, query: str, *args: Any, **kwargs: Any
    ) -> tuple[list[dict[str, str]], bool]:
        """Fuzzy, paginated HCP/HCO account search over the CRM mappings."""
        return external_crm_mappings.search_accounts_by_type_fuzzy(
            mapping_type, query, *args, **kwargs
        )

    # ---------- the CRM use cases (routes, voice, alignments) ----------

    def services(self, provider: str, tenant: str) -> Any:
        """The tenant's CRM v2 use cases (``resolve_crm``)."""
        return resolve_crm(provider, tenant)

    # ---------- for voice (end of call) ----------

    async def upsert_inbound_call(self, entry: CallLogEntry) -> None:
        """Mirror a confirmed CRM call into ``crm_call_records`` (old
        ``CrmCallLogAdapter().upsert_inbound``; logs and swallows failures)."""
        await CrmCallLogAdapter().upsert_inbound(entry)

    # ---------- for admin: CRM Overview (phase 8) ----------

    async def overview_summary(self, *args: Any, **kwargs: Any) -> dict:
        """Submitted and stuck counts (``CrmOverviewService.get_summary``)."""
        return await CrmOverviewService.get_summary(*args, **kwargs)

    async def overview_users(self, *args: Any, **kwargs: Any) -> tuple:
        """Submit counts per call owner (``CrmOverviewService.list_users``)."""
        return await CrmOverviewService.list_users(*args, **kwargs)

    async def overview_sessions(self, *args: Any, **kwargs: Any) -> tuple:
        """Per-session CRM state (``CrmOverviewService.list_sessions``)."""
        return await CrmOverviewService.list_sessions(*args, **kwargs)

    # ---------- for the partner CRM-read API (phase 8) ----------

    def list_rep_calls(self, *args: Any, **kwargs: Any) -> dict:
        """A rep's (or every rep's) post-call sessions with their CRM state
        (``partner_calls.list_rep_calls``; raises its errors)."""
        return _partner_calls.list_rep_calls(*args, **kwargs)


__all__ = ["CallLogging"]
