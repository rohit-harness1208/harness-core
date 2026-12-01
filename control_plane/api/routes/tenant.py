"""``/tenant``: sign-in options for an email, and the signed-in user's settings.

Copied from ``tenant.routes.tenant``.

- ``tenant_public_router``: ``GET /details`` (no user). The host is the
  request's ``Origin``, else its ``Referer`` origin, else the request URL; the
  options come from auth's ``LoginService.get_login_options`` (a classmethod:
  nothing is built per request, as before).
- ``tenant_protected_router``: ``GET /settings`` behind ``CurrentUser``; the
  body is tenancy's ``resolve_client_settings``. ``None`` is the old 404, and
  ``FlagLookupError`` (CRM v2 eligibility unknown) propagates: the app maps
  it to the old 503 with ``Retry-After: 5``.

The settings are always read for the deployment's tenant (tenancy's rule);
the tenant named in the 400/404 details is the old one (the token's tenant,
else ``TENANT_NAME``), so the answers read as before.

- ``GET /tams`` (``tenant_protected_router``): the admin TAM list. The old
  service's admin-role check (403) runs here first, then tenancy's
  ``TamDirectory`` lists the directory of the tenant the caller names.
"""

from __future__ import annotations

from typing import Annotated
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_feature_flag_service
from control_plane.api.middleware.response_transformer import StandardResponse
from control_plane.api.schemas.tenant import TenantDetailsResponse
from control_plane.auth import LoginService, is_crm_admin
from control_plane.auth.dependencies import CurrentUser, get_tenant_settings_service
from control_plane.auth.domain.roles import BASE_APPLICATION_ROLES
from control_plane.tenancy import (
    Caller,
    FeatureFlagService,
    TamDirectory,
    TenantContext,
    TenantSettingsService,
    get_tenant_context,
    resolve_client_settings,
)

tenant_public_router = APIRouter(prefix="/tenant", tags=["tenant"])
tenant_protected_router = APIRouter(prefix="/tenant", tags=["tenant"])
logger = get_logger(__name__)


@tenant_public_router.get("/details", response_model=TenantDetailsResponse | None)
async def get_tenant_details(
    request: Request,
    email: str = Query(..., description="User email to determine tenant"),
):
    """
    Get tenant configuration details based on email domain

    Args:
        email: User email address

    Returns:
        TenantDetailsResponse: Tenant configuration with SSO providers

    Raises:
        HTTPException: 404 if tenant not found or not supported
    """

    try:
        # Get the client origin from headers (where the request came from)
        origin = request.headers.get("origin")
        referer = request.headers.get("referer")

        # Use origin first, fallback to referer, then to request URL
        if origin:
            host = origin
        elif referer:
            parsed_referer = urlparse(referer)
            host = f"{parsed_referer.scheme}://{parsed_referer.netloc}"
        else:
            host = f"{request.url.scheme}://{request.url.netloc}"

        tenant_details = LoginService.get_login_options(email, host)

        if not tenant_details:
            domain = LoginService.extract_domain_from_email(email)
            logger.warning("Tenant not found or not supported for domain: %s", domain)
            raise HTTPException(
                status_code=404,
                detail=f"Tenant not found or not supported for domain: {domain}",
            )

        return tenant_details

    except ValueError as e:
        logger.error("Invalid email format: %s", email)
        raise HTTPException(status_code=400, detail=f"Invalid email format: {str(e)}")
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error getting tenant details: %s", str(e))
        raise HTTPException(
            status_code=500, detail="Internal server error while getting tenant details"
        )


@tenant_protected_router.get("/settings")
async def get_tenant_settings(
    user: CurrentUser,
    context: Annotated[TenantContext, Depends(get_tenant_context)],
    settings: Annotated[TenantSettingsService, Depends(get_tenant_settings_service)],
    flags: Annotated[FeatureFlagService, Depends(get_feature_flag_service)],
):
    """
    Get tenant settings (theme, feature flags, menu options) for the current tenant.

    Requires authentication. Per-user feature flags are evaluated and merged
    into feature_flags (see ``control_plane.tenancy.resolve_client_settings``).
    """
    resolved = await resolve_client_settings(
        context,
        Caller(
            sub=user.sub,
            email=user.email,
            email_verified=user.email_verified,
            provider_user_id=user.provider_user_id,
            role=user.role,
        ),
        is_crm_admin(user.role),
        settings=settings,
        flags=flags,
    )
    if resolved is None:
        raise HTTPException(
            status_code=404,
            detail=f"Tenant settings not found for tenant: {context.data_tenant}",
        )
    return resolved


@tenant_protected_router.get("/tams")
async def get_tam_list(
    user: CurrentUser,
    tenant: str = Query(description="Tenant identifier"),
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    limit: int = Query(10, ge=1, le=100, description="Records per page (max 100)"),
    search: str = Query(
        None, description="Case-insensitive search phrase across TAM fields"
    ),
):
    """
    Get paginated list of TAMs (Territory Account Managers) for a tenant with optional search.

    Requires authentication and proper role permissions.

    Args:
        tenant: Tenant identifier
        page: Page number (1-based, default: 1)
        limit: Records per page (1-100, default: 10)
        search: Case-insensitive search phrase across TAM fields (optional)
        user: Authenticated user (from JWT token)

    Returns:
        Paginated response with TAM records and pagination metadata

    Raises:
        HTTPException: 403 if user doesn't have permission to access TAM list
        HTTPException: 500 if internal server error occurs
    """
    try:
        search_info = f" with search: '{search}'" if search else ""
        logger.info(
            f"User {user.sub} requesting TAM list for tenant: {tenant}, page: {page}, limit: {limit}{search_info}"
        )

        # The old service's first step: only certain roles can access TAM list.
        has_access: bool = user.role in [
            BASE_APPLICATION_ROLES.TENANT_ADMIN_USER.value,
            BASE_APPLICATION_ROLES.acme_ADMIN_USER.value,
            BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value,
        ]
        if not has_access:
            raise HTTPException(
                status_code=403,
                detail="Access denied: You don't have permission to access TAM list",
            )

        result = TamDirectory.get_list_of_tams(user, tenant, page, limit, search)

        logger.info(
            f"Returning {len(result['data'])} TAM records (page {page}/{result['pages']}) for tenant: {tenant}"
        )

        # Use StandardResponse.paginated for consistent response format
        return StandardResponse.paginated(
            data=result["data"],
            total=result["total"],
            page=result["page"],
            limit=result["limit"],
            code=200,
        )

    except HTTPException:
        # Re-raise HTTPExceptions (like 403 access denied)
        raise
    except ValueError as e:
        logger.warning(f"Invalid tenant value for TAM list: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting TAM list for tenant {tenant}: {str(e)}")
        raise HTTPException(
            status_code=500, detail="Internal server error while getting TAM list"
        )


__all__ = ["tenant_protected_router", "tenant_public_router"]
