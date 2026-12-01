"""Copied from
``integrations/services/post_call_export/validate_post_call_session.py``.
Changes: ``SessionService`` calls go through ``Conversations``; ``User`` is the
auth copy. ``HTTPException`` stays as today (architecture web-framework list).
"""

from fastapi import HTTPException

from control_plane.auth import User
from control_plane.features.conversations import Conversations


def _get_hcp_value(hcp: dict, snake_key: str, camel_key: str):
    return hcp.get(snake_key) or hcp.get(camel_key)


# TODO: Create request and response data model here
async def validate_and_get_session(
    session_id: str,
    user: User,
):
    session_metadata = await Conversations().get_session_metadata(session_id, user)

    # Validate session type
    if session_metadata.get("session_type") != "post_call":
        raise HTTPException(
            status_code=400,
            detail="Cannot export: Session is not post_call type",
        )

    # Validate mode of interaction
    if not session_metadata.get("mode_of_interaction"):
        raise HTTPException(
            status_code=400,
            detail="Cannot export: Missing mode_of_interaction",
        )

    # Tenants that opt out via `crm_v1_requires_hcp_site_corp` let a rep
    # start/save a CRM draft without a captured HCP/HCO — they select one
    # manually in the form, and the account requirement is enforced at the Crm
    # write layer. Other tenants keep the strict HCP gate.
    if Conversations().crm_v1_requires_hcp_site_corp():
        # Validate HCPs array
        hcps = session_metadata.get("hcps", [])
        if not hcps or len(hcps) == 0:
            raise HTTPException(
                status_code=400,
                detail="Cannot export: No HCPs found in session",
            )

        # Validate that at least one HCP can anchor the CRM draft.
        has_hcp_with_required_fields = any(
            _get_hcp_value(hcp, "hcp_site_id", "hcpSiteId")
            and _get_hcp_value(hcp, "hcp_corp_id", "hcpCorpId")
            for hcp in hcps
            if isinstance(hcp, dict)
        )
        if not has_hcp_with_required_fields:
            raise HTTPException(
                status_code=400,
                detail="Cannot export: No HCPs with required fields (hcp_site_id, hcp_corp_id) found in session",
            )

    return session_metadata
