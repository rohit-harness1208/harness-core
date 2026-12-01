"""``/integrations``: CRM v1 post-call export (one client today; removed when it
moves to v2).

Copied from ``integrations.routes.integration``. Same paths, methods, status
codes and bodies. Changes: ``CurrentUser`` (behind the ``protected`` group)
instead of ``get_required_user``; ``ENVIRONMENT`` comes from Settings; the
services are this feature's v1 copies. ``HTTPException`` / ``Request`` stay as
they are in the v1 services (see the architecture test's web-framework list).
"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from libs.data_models.integrations.hco_lookup_models import (
    HcoInfo,
    HcoLookupRequest,
    HcoLookupResponse,
)
from libs.data_models.integrations.hco_territory_validation_models import (
    HcoTerritoryValidationRequest,
    HcoTerritoryValidationResponse,
)
from libs.data_models.integrations.hcp_territory_validation_models import (
    HcpTerritoryValidationRequest,
    HcpTerritoryValidationResponse,
)
from libs.data_models.integrations.post_call_crm_logging.post_call_crm_logging_request_models import (
    PostCallCrmUserLoggingConfigRequest,
)
from libs.data_models.integrations.post_call_export_models import (
    PostCallExportRequestModels,
    PostCallExportResponse,
)

from control_plane.auth.dependencies import CurrentUser
from control_plane.config import get_settings
from control_plane.features.call_logging.services.v1.crm_schema import CrmSchemaService
from control_plane.features.call_logging.services.v1.hco_lookup import HcoLookupService
from control_plane.features.call_logging.services.v1.hco_territory_validation import (
    HcoTerritoryValidationService,
)
from control_plane.features.call_logging.services.v1.hcp_territory_validation import (
    HcpTerritoryValidationService,
)
from control_plane.features.call_logging.services.v1.post_call_export import (
    PostCallExportService,
)

crm_v1_router = APIRouter(prefix="/integrations", tags=["integrations"])
post_call_export_service = PostCallExportService()
hco_lookup_service = HcoLookupService()
crm_schema_service = CrmSchemaService()
hcp_territory_validation_service = HcpTerritoryValidationService()
hco_territory_validation_service = HcoTerritoryValidationService()


@crm_v1_router.get("/post-call-crm-logging/{provider}/schema/{provider_user_id}")
async def get_user_post_call_crm_logging_schema(
    provider: str,
    provider_user_id: str,
    current_hcp_mdm_id: Optional[str] = None,
):
    try:
        # Parse comma-separated HCP MDM IDs into a list
        hcp_mdm_ids = None
        if current_hcp_mdm_id:
            hcp_mdm_ids = [id.strip() for id in current_hcp_mdm_id.split(",")]

        request = PostCallCrmUserLoggingConfigRequest(
            provider_user_id=provider_user_id,
            provider=provider,
            current_hcp_mdm_ids=hcp_mdm_ids,
        )
        return await crm_schema_service.get_user_post_call_crm_logging_schema(request)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500, detail="Error getting user post call crm logging schema"
        )


@crm_v1_router.get("/post-call-crm-logging/{provider}/{entity_type}/{target_value}")
async def get_provider_value(
    provider: str,
    target_value: str,
    entity_type: str,
):
    try:
        """possible entity type = HCP or HCO only"""
        if entity_type not in ["HCP", "HCO"]:
            raise HTTPException(
                400, detail="Invalid entity type it should be HCP or HCO"
            )
        if entity_type == "HCO":
            site_info = await post_call_export_service.get_hco_address_details(
                target_value
            )
            return {
                "provider_id": target_value,
                "site_info": site_info,
            }
        provider_id = await post_call_export_service.get_data_from_mapping_table(
            target_value, entity_type
        )
        site_info = await post_call_export_service.get_hco_address_details(provider_id)
        return {
            "provider_id": provider_id,
            "site_info": site_info,
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Error getting provider value")


@crm_v1_router.get("/post-call-crm-logging/{provider}/{session_id}")
async def get_post_call_export_details(
    user: CurrentUser,
    http_request: Request,
    session_id: str,
    provider: str,
    type: str,  # via query params
):
    try:
        request = PostCallExportRequestModels(
            session_id=session_id,
            provider=provider,
            type=type,
        )
        return await post_call_export_service.get_post_call_export_details(
            request, user, http_request=http_request
        )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500, detail="Error getting post call export config"
        )


@crm_v1_router.post(
    "/post-call-crm-logging/crm/hco-lookup", response_model=HcoLookupResponse
)
async def get_hcos_for_hcps(
    user: CurrentUser,
    request: HcoLookupRequest,
):
    """
    Get HCO (Healthcare Organization) information for a list of HCPs.

    This endpoint accepts a list of HCP Crm Account IDs and returns
    the associated HCO information including names and addresses.

    Args:
        request: HcoLookupRequest containing list of HCP provider IDs
        user: Authenticated user

    Returns:
        HcoLookupResponse with list of unique HCOs and their details

    Raises:
        HTTPException: 400 if request is invalid
        HTTPException: 500 if Crm query fails
    """
    try:
        hcos = await hco_lookup_service.get_hcos_for_hcps(request.hcp_provider_ids)

        return HcoLookupResponse(
            hcos=[HcoInfo(**hco) for hco in hcos], total_count=len(hcos)
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error fetching HCOs for HCPs: {str(e)}"
        )


@crm_v1_router.post("/post-call-crm-logging/{provider}/{session_id}")
async def log_post_call_note(
    user: CurrentUser,
    session_id: str,
    export_response: PostCallExportResponse,
):
    """
    Log post-call note to Crm CRM using export response data.

    Args:
        export_response: PostCallExportResponse containing all the data needed for logging
        user: Authenticated user

    Returns:
        Result of the post-call submission to Crm CRM
        :param user:
        :param export_response:
        :param session_id:
    """
    if get_settings().crm.environment == "prod" and user.role != "user":
        raise HTTPException(
            status_code=403,
            detail="Admin users are not allowed to save notes to CRM",
        )

    try:
        result = await post_call_export_service.post_call_log_note(
            session_id=session_id,
            user=user,
            export_response=export_response,
        )
        return "Post-call note logged successfully"
        # "message": "Post-call note logged successfully",
        # "success": result.get("success", False),
        # "crm_response": result,

    except ValueError as e:
        raise HTTPException(
            status_code=400, detail=f"Invalid data for post-call logging: {str(e)}"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error logging post-call note: {str(e)}"
        )


@crm_v1_router.post(
    "/post-call-crm-logging/crm/validate/territory",
    response_model=HcpTerritoryValidationResponse,
)
async def validate_hcps_in_territory(
    user: CurrentUser,
    http_request: Request,
    request: HcpTerritoryValidationRequest,
):
    """
    Validate which HCPs belong to the authenticated user's territory.

    This endpoint accepts a provider user ID and a list of HCPs, and returns
    which HCPs are in the user's territory and which are not.

    Args:
        http_request: FastAPI Request object (used for User-Agent detection)
        request: HcpTerritoryValidationRequest containing provider_user_id and list of HCPs
        user: Authenticated user

    Returns:
        HcpTerritoryValidationResponse with valid/invalid HCP IDs and details

    Raises:
        HTTPException: 400 if request is invalid
        HTTPException: 500 if validation fails
    """
    try:
        result = await hcp_territory_validation_service.validate_hcps_in_user_territory(
            request, http_request=http_request
        )
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error validating HCPs in territory: {str(e)}"
        )


@crm_v1_router.post(
    "/post-call-crm-logging/crm/validate/hco-territory",
    response_model=HcoTerritoryValidationResponse,
)
async def validate_hcos_in_territory(
    user: CurrentUser,
    http_request: Request,
    request: HcoTerritoryValidationRequest,
):
    """
    Validate which HCOs (parent accounts of the given HCPs) are aligned to
    the authenticated TAM's territory.

    Accepts a TAM unix_id and a list of HCP Crm Account IDs, and returns
    which parent HCOs are aligned to that TAM's territory.

    Args:
        request: HcoTerritoryValidationRequest containing provider_user_id and hcp_provider_ids
        user: Authenticated user

    Returns:
        HcoTerritoryValidationResponse with aligned HCO IDs, names, and alignment flag

    Raises:
        HTTPException: 500 if validation fails
    """
    try:
        result = await hco_territory_validation_service.validate_hcos_in_user_territory(
            request, http_request=http_request
        )
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error validating HCOs in territory: {str(e)}"
        )
