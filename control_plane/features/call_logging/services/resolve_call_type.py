"""ResolveCallType use-case — the current selection → the derived call type.

The FE passes HCO / HCP ids / product ids through; the tenant provider's engine
decides the Call Type. Orchestration only; the rule lives in the tenant.

Copied from ``integrations/v2/application/resolve_call_type.py``. Changes:
imports point at this feature's copies (and connectors' recorded copies);
nothing else changed.
"""

from control_plane.features.call_logging.domain.ports.crm_provider import (
    CrmProviderPort,
)


class ResolveCallType:
    def __init__(self, provider: CrmProviderPort):
        self._provider = provider

    def execute(
        self,
        hco: str | None,
        hcp_ids: list[str] | None,
        product_ids: list[str] | None,
        items_dropped: list[dict] | None = None,
    ) -> dict:
        # items_dropped is the FE's forwarded read-only "Items Dropped" (see
        # hydrate.py) — the FE never decides "has a sample", same as it never
        # decides the call type itself; that's why a call that already has a
        # real dropped Sample must keep showing "with Sample" while the rep
        # edits, not just at submit time.
        call_type = self._provider.derive_call_type(
            has_hco=bool(hco),
            hcp_count=len(hcp_ids or []),
            has_products=bool(product_ids),
            has_sample=self._provider.has_dropped_sample(items_dropped),
        )
        return {"call_type": call_type}
