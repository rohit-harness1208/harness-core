"""Response shapes of the ``/tenant`` routes.

Copied from ``libs.data_models.tenant_model`` (``SSOProvider``,
``TenantDetailsResponse``): the ``response_model`` of ``GET /tenant/details``,
same fields, order and defaults. The email/password options reuse tenancy's
``EmailPasswordConfig``, which has the same fields and defaults as the old one.
"""

from __future__ import annotations

from pydantic import BaseModel

from control_plane.tenancy import EmailPasswordConfig


class SSOProvider(BaseModel):
    """SSO Provider configuration"""

    idp: str
    name: str
    type: str  # "PingOne", "Okta", "SAML", etc.
    redirect_url: str
    display_name: str  # User-friendly name like "Login with Company SSO"
    enabled: bool = True


class TenantDetailsResponse(BaseModel):
    """Response model for get_tenant_details API"""

    tenant_id: str
    domain: str
    name: str
    sso_providers: list[SSOProvider]
    email_password_config: EmailPasswordConfig
    default_sso_provider: SSOProvider | None = None


__all__ = ["SSOProvider", "TenantDetailsResponse"]
