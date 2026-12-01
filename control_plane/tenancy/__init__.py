"""Tenants, tenant settings, feature flags, personas, TenantContext and the client registry. No routes."""

from control_plane.tenancy.domain.client_config import (
    ClientConfig,
    Connectors,
    EmailPasswordConfig,
    LoginDomain,
    SsoProvider,
)
from control_plane.tenancy.domain.extensions import (
    DuplicateExtension,
    ExtensionRegistry,
    MissingExtension,
)
from control_plane.tenancy.domain.personas import Persona, PersonaAssignment
from control_plane.tenancy.domain.tenant_config_source import TenantConfigSource
from control_plane.tenancy.domain.tenant_context import (
    TenantContext,
    TenantMismatch,
    canonical_tenant_name,
)
from control_plane.tenancy.domain.text_normalizer import TextNormalizer
from control_plane.tenancy.domain.user_attributes import UserAttributeSource
from control_plane.tenancy.domain.user_directory import UserDirectory
from control_plane.tenancy.services import session_flags
from control_plane.tenancy.services.client_config import (
    ClientConfigError,
    find_client_config,
    load_client_config,
)
from control_plane.tenancy.services.client_settings import (
    Caller,
    resolve_client_settings,
)
from control_plane.tenancy.services.extensions import (
    client_extensions,
    client_pack_extensions,
    client_user_directory,
    get_extensions,
    load_extensions,
    resolve_client_alias,
)
from control_plane.tenancy.services.feature_flags import (
    FeatureFlagService,
    FlagLookupError,
)
from control_plane.tenancy.services.medical_terms import replace_medical_terms
from control_plane.tenancy.services.personas import PersonaService
from control_plane.tenancy.services.posthog_flags import PostHogFlags
from control_plane.tenancy.services.tams import TamDirectory
from control_plane.tenancy.services.tenant_context import (
    build_tenant_context,
    ensure_token_tenant,
    get_tenant_context,
    tenant_key,
)
from control_plane.tenancy.services.tenant_ids import get_tenant_id_by_name
from control_plane.tenancy.services.tenant_settings import TenantSettingsService

__all__ = [
    "TamDirectory",
    "replace_medical_terms",
    "resolve_client_alias",
    "session_flags",
    "UserDirectory",
    "TextNormalizer",
    "TenantConfigSource",
    "Caller",
    "ClientConfig",
    "ClientConfigError",
    "Connectors",
    "DuplicateExtension",
    "EmailPasswordConfig",
    "ExtensionRegistry",
    "FeatureFlagService",
    "FlagLookupError",
    "LoginDomain",
    "MissingExtension",
    "Persona",
    "PersonaAssignment",
    "PersonaService",
    "PostHogFlags",
    "SsoProvider",
    "TenantContext",
    "TenantMismatch",
    "TenantSettingsService",
    "UserAttributeSource",
    "build_tenant_context",
    "canonical_tenant_name",
    "ensure_token_tenant",
    "find_client_config",
    "client_extensions",
    "client_pack_extensions",
    "client_user_directory",
    "get_extensions",
    "get_tenant_context",
    "get_tenant_id_by_name",
    "load_extensions",
    "load_client_config",
    "resolve_client_settings",
    "tenant_key",
]
