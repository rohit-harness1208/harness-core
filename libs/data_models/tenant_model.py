from typing import Dict, List, Optional

from pydantic import BaseModel


class SSOProvider(BaseModel):
    """SSO Provider configuration"""

    idp: str
    name: str
    type: str  # "PingOne", "Okta", "SAML", etc.
    redirect_url: str
    display_name: str  # User-friendly name like "Login with Company SSO"
    enabled: bool = True


class EmailPasswordConfig(BaseModel):
    """Email/Password login configuration"""

    enabled: bool = True
    allow_signup: bool = False
    require_email_verification: bool = True
    min_password_length: int = 8
    require_uppercase: bool = True
    require_lowercase: bool = True
    require_digits: bool = True
    require_symbols: bool = True


class TenantConfig(BaseModel):
    """Tenant configuration model"""

    tenant_id: str
    domain: str
    name: str
    sso_providers: List[SSOProvider]
    email_password_config: EmailPasswordConfig
    enabled: bool = True
    auth_broker: str = "cognito"  # "cognito" or "aad"


class TenantDetailsResponse(BaseModel):
    """Response model for get_tenant_details API"""

    tenant_id: str
    domain: str
    name: str
    sso_providers: List[SSOProvider]
    email_password_config: EmailPasswordConfig
    default_sso_provider: Optional[SSOProvider] = None


class MenuOptionNavigation(BaseModel):
    """Navigation target for a menu option (e.g. URL)."""

    url: Optional[str] = None


class MenuOption(BaseModel):
    """Single menu option (label, navigation, action)."""

    label: str
    navigation: Optional[MenuOptionNavigation] = None
    action: str  # e.g. "web_navigation", "sign_out"
    data: Optional[str]


class TenantSettingsResponse(BaseModel):
    """Response model for get_tenant_settings API (theme, feature flags, menu, branding, legal)."""

    tenant_name: str
    tenant_id: str
    theme: Dict[str, str]
    environment: str
    feature_flags: Dict[str, bool]
    menu_options: List[MenuOption]
    logo: Optional[str] = None
    title: Optional[str] = None
    powered_by: Optional[str] = None
    default_prompts: Optional[List[str]] = None
    persona_prompts: Optional[Dict[str, List[str]]] = None
    terms_and_conditions: Optional[str] = None
    privacy_policy: Optional[str] = None
