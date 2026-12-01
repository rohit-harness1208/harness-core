"""The field insights routes: HCP directory (v1, v2), alignments, target lists,
rep dashboard and IO alerts, mounted for every client.

One module per old route file, so each stays a recognisable copy. The two
routes a client opts into when its provider loads, ``territory`` (territory
map) and ``alerts`` (live alerts), are NOT imported here: ``api/client_routers``
imports them by name inside the provider check, as the old client routers
were, so app startup never depends on them.
"""

from control_plane.api.routes.field_insights.alignments import alignments_router
from control_plane.api.routes.field_insights.hcp import hcp_router
from control_plane.api.routes.field_insights.hcp_v2 import hcp_v2_router
from control_plane.api.routes.field_insights.io_alerts import io_alerts_router
from control_plane.api.routes.field_insights.rep_dashboard import rep_dashboard_router
from control_plane.api.routes.field_insights.target_lists import target_lists_router

__all__ = [
    "alignments_router",
    "hcp_router",
    "hcp_v2_router",
    "io_alerts_router",
    "rep_dashboard_router",
    "target_lists_router",
]
