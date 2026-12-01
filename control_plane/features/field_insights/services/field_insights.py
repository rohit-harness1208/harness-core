"""``FieldInsights``: what the rest of Harness may ask this feature to do.

HCP directory (v1, v2), alignments, saved target lists, the rep dashboard,
alerts (live client source and the IO alerts table) and the smart-routing
territory map. Each method hands off to the copied service with the same
arguments, so the answers and errors are the old ones (refusals raise
``RequestRejected`` with the old status and detail). Methods other features
need (analytics' scorecard uses ``resolve_provider_user_id``) are added or used
in their phases.

The live-alerts and smart-routing services are imported when first used, not
with this module: before, they were only imported by the client routers that
the app loads inside the provider check (a failure there was logged and the
routes skipped), so app startup never depended on them. It still does not
(see ``api/client_routers.py``).
"""

from __future__ import annotations

from typing import Any, Optional

from control_plane.auth import User
from control_plane.features.field_insights.extension_points import (
    LiveAlertSource,
    SmartRoutingSource,
)
from control_plane.features.field_insights.services import alignments_live
from control_plane.features.field_insights.services.hcp_directory import HCPService
from control_plane.features.field_insights.services.hcp_directory_v2 import (
    HCPServiceV2,
)
from control_plane.features.field_insights.services.io_alerts import IOAlertService
from control_plane.features.field_insights.services.provider_user import (
    _resolve_provider_user_id,
)
from control_plane.features.field_insights.services.rep_dashboard.dashboard import (
    RepDashboardService,
)
from control_plane.features.field_insights.services.target_lists import (
    TargetListService,
)
from control_plane.tenancy import client_extensions


class FieldInsights:
    # ---------- shared ----------

    @staticmethod
    def resolve_provider_user_id(
        user: User, provider_user_id_override: Optional[str]
    ) -> str:
        """The field user to view: the caller's own id, or (admin roles only)
        the override; ``RequestRejected`` 403 otherwise."""
        return _resolve_provider_user_id(user, provider_user_id_override)

    # ---------- HCP directory v1 ----------

    def list_hcps(self, **kwargs: Any) -> dict:
        return HCPService.get_all_hcps(**kwargs)

    def list_sites(self, **kwargs: Any) -> dict:
        return HCPService.get_all_sites(**kwargs)

    def hcp_specialties(self, *args: Any, **kwargs: Any) -> list:
        return HCPService.get_specialties(*args, **kwargs)

    async def interaction_history(self, *args: Any, **kwargs: Any) -> list:
        return await HCPService.get_interaction_history(*args, **kwargs)

    def get_hcp(self, **kwargs: Any) -> Any:
        return HCPService.get_hcp_by_id(**kwargs)

    def get_site(self, **kwargs: Any) -> Any:
        return HCPService.get_site_by_id(**kwargs)

    # ---------- HCP directory v2 ----------

    def list_hcps_v2(self, **kwargs: Any) -> dict:
        return HCPServiceV2.get_all_hcps(**kwargs)

    def list_sites_v2(self, **kwargs: Any) -> dict:
        return HCPServiceV2.get_all_sites(**kwargs)

    def list_filters_v2(self) -> Optional[list[dict]]:
        return HCPServiceV2.get_list_filters()

    def list_tabs_v2(self) -> Optional[list[dict]]:
        return HCPServiceV2.get_list_tabs()

    def hcp_specialties_v2(self, *args: Any, **kwargs: Any) -> list:
        return HCPServiceV2.get_specialties(*args, **kwargs)

    def get_hcp_v2(self, **kwargs: Any) -> Any:
        return HCPServiceV2.get_hcp_by_id(**kwargs)

    def get_site_v2(self, **kwargs: Any) -> Any:
        return HCPServiceV2.get_site_by_id(**kwargs)

    # ---------- alignments ----------

    def search_alignments(self, **kwargs: Any) -> dict:
        return HCPServiceV2.search_alignments(**kwargs)

    def search_hco_hierarchy(self, **kwargs: Any) -> dict:
        return HCPServiceV2.search_hco_hierarchy(**kwargs)

    async def ranked_accounts(self, *args: Any, **kwargs: Any) -> Any:
        return await alignments_live.ranked_accounts(*args, **kwargs)

    # ---------- saved target lists ----------

    def save_target_list(self, *args: Any, **kwargs: Any) -> dict:
        return TargetListService.save_target_list(*args, **kwargs)

    def list_target_lists(self, *args: Any, **kwargs: Any) -> list:
        return TargetListService.list_target_lists(*args, **kwargs)

    def get_target_list(self, *args: Any, **kwargs: Any) -> Optional[dict]:
        return TargetListService.get_target_list(*args, **kwargs)

    def delete_target_list(self, *args: Any, **kwargs: Any) -> bool:
        return TargetListService.delete_target_list(*args, **kwargs)

    # ---------- rep dashboard ----------

    async def dashboard(self, *args: Any, **kwargs: Any) -> dict:
        return await RepDashboardService.get_dashboard(*args, **kwargs)

    async def territory_section(self, *args: Any, **kwargs: Any) -> dict:
        return await RepDashboardService.get_territory_section(*args, **kwargs)

    async def usage_section(self, *args: Any, **kwargs: Any) -> dict:
        return await RepDashboardService.get_usage_section(*args, **kwargs)

    async def peers_section(self, *args: Any, **kwargs: Any) -> dict:
        return await RepDashboardService.get_peers_section(*args, **kwargs)

    # ---------- alerts ----------

    async def list_alerts(self, *args: Any, **kwargs: Any) -> list:
        """Live alerts from the client's alert source, for one rep."""
        from control_plane.features.field_insights.services.alerts import (
            AlertService,
        )

        return await AlertService.list_alerts(*args, **kwargs)

    async def list_io_alerts(self, *args: Any, **kwargs: Any) -> Any:
        return await IOAlertService.list_alerts(*args, **kwargs)

    async def list_insight_summaries(self, *args: Any, **kwargs: Any) -> Any:
        return await IOAlertService.list_insight_summaries(*args, **kwargs)

    # ---------- client providers (the routes' "capability check") ----------

    @staticmethod
    def smart_routing_provider(tenant_id: str) -> object:
        """The client's smart-routing provider; ``LookupError`` when the client
        ships none (the territory routes are then not mounted)."""
        return client_extensions(tenant_id).get(SmartRoutingSource)

    @staticmethod
    def alerts_source_provider(tenant_id: str) -> object:
        """The client's alert-source provider; ``LookupError`` when the client
        ships none (the live alerts route is then not mounted)."""
        return client_extensions(tenant_id).get(LiveAlertSource)

    # ---------- smart routing (territory map) ----------

    def smart_routing_service(self, tenant_id: str) -> Any:
        """``SmartRoutingService(provider, GoogleRoutingService())`` for the
        tenant, as the old route's dependency built it per request. The
        client's provider lookup raises ``LookupError`` / ``ValueError`` /
        ``TypeError`` as before."""
        from control_plane.features.field_insights.services.smart_routing.google_routing_service import (  # noqa: E501
            GoogleRoutingService,
        )
        from control_plane.features.field_insights.services.smart_routing.smart_routing_service import (  # noqa: E501
            SmartRoutingService,
        )

        provider = client_extensions(tenant_id).get(SmartRoutingSource)
        routing = GoogleRoutingService()
        return SmartRoutingService(provider, routing)


__all__ = ["FieldInsights"]
