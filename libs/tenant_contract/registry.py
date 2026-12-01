"""
Registry for resolving provider implementations by identifier.
Uses convention-based dynamic import:
- libs.tenant_configs.<tenant_id>.prompts must expose get_prompt_provider()
- libs.tenant_configs.<tenant_id>.vapi must expose get_vapi_tools_provider() and get_vapi_agent_config_provider()
- libs.tenant_configs.<tenant_id>.workflow_tools must expose get_workflow_tools_provider()
- libs.tenant_configs.<tenant_id>.config must expose get_tenant_config_provider()
- libs.tenant_configs.<tenant_id>.text_processing must expose get_text_processing_provider()
No tenant names or concrete implementations are referenced here.
"""

import logging
import pkgutil
from importlib import import_module
from typing import TYPE_CHECKING

from libs.tenant_contract.alerts import AlertSourceProvider
from libs.tenant_contract.config import TenantConfigProvider
from libs.tenant_contract.hcp_directory import HCPDirectoryProvider
from libs.tenant_contract.notifications import NotificationProvider
from libs.tenant_contract.prompts import PromptProvider
from libs.tenant_contract.smart_routing import SmartRoutingProvider
from libs.tenant_contract.text_processing import TextProcessingProvider
from libs.tenant_contract.user_seeder import UserSeederProvider
from libs.tenant_contract.vapi_config import VapiAgentConfigProvider, VapiToolsProvider
from libs.tenant_contract.workflow import WorkflowProvider
from libs.tenant_contract.workflow_tools import WorkflowToolsProvider

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_alias_map: dict[str, str] | None = None


def _build_alias_map() -> dict[str, str]:
    """Auto-discover tenant aliases by scanning tenant_configs packages.

    Each tenant package can declare ``ALIASES: list[str]`` in its ``__init__.py``.
    """
    alias_map: dict[str, str] = {}
    try:
        tenant_configs = import_module("libs.tenant_configs")
    except ImportError:
        return alias_map

    for importer, pkg_name, is_pkg in pkgutil.iter_modules(
        tenant_configs.__path__, tenant_configs.__name__ + "."
    ):
        if not is_pkg:
            continue
        try:
            mod = import_module(pkg_name)
        except ImportError:
            continue
        aliases: list[str] = getattr(mod, "ALIASES", [])
        # tenant_id is the last segment of the package name
        tenant_id = pkg_name.rsplit(".", 1)[-1]
        for alias in aliases:
            normalized = alias.strip().lower()
            if normalized in alias_map:
                logger.warning(
                    "Duplicate tenant alias %r: %s vs %s",
                    normalized,
                    alias_map[normalized],
                    tenant_id,
                )
            alias_map[normalized] = tenant_id
    return alias_map


def resolve_tenant_alias(tenant_name: str) -> str:
    """Resolve a tenant alias to its canonical tenant_id.

    If *tenant_name* matches a declared alias, the canonical id is returned.
    Otherwise the original name (lowered/stripped) is returned as-is.
    """
    global _alias_map
    if _alias_map is None:
        _alias_map = _build_alias_map()
    normalized = str(tenant_name or "").strip().lower()
    return _alias_map.get(normalized, normalized)


def _require_tenant_id(tenant_id: str) -> str:
    if not tenant_id or not str(tenant_id).strip():
        raise ValueError("tenant_id is required")
    return str(tenant_id).strip().lower()


def _import_tenant_module(module_path: str, tenant_id: str, provider_kind: str):
    try:
        return import_module(module_path)
    except ImportError as e:
        failed_name = getattr(e, "name", None) or getattr(e, "msg", "")
        if failed_name == module_path:
            raise LookupError(
                f"No {provider_kind} for tenant_id={tenant_id!r}: {module_path} not found"
            ) from e
        raise


def get_prompt_provider(tenant_id: str) -> PromptProvider:
    """
    Return the PromptProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.prompts defines get_prompt_provider()
    returning an instance of PromptProvider.
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.prompts"
    mod = _import_tenant_module(module_path, tenant_id, "prompt provider")
    get_provider = getattr(mod, "get_prompt_provider", None)
    if get_provider is None:
        raise ValueError(f"Module {module_path} must define get_prompt_provider()")
    provider = get_provider()
    if not isinstance(provider, PromptProvider):
        raise TypeError(
            f"get_prompt_provider() from {module_path} must return a PromptProvider"
        )
    return provider


def get_vapi_tools_provider(tenant_id: str) -> VapiToolsProvider:
    """
    Return the VapiToolsProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.vapi defines get_vapi_tools_provider()
    returning an instance of VapiToolsProvider.
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.vapi"
    mod = _import_tenant_module(module_path, tenant_id, "VAPI tools provider")
    get_provider = getattr(mod, "get_vapi_tools_provider", None)
    if get_provider is None:
        raise ValueError(f"Module {module_path} must define get_vapi_tools_provider()")
    provider = get_provider()
    if not isinstance(provider, VapiToolsProvider):
        raise TypeError(
            f"get_vapi_tools_provider() from {module_path} must return a VapiToolsProvider"
        )
    return provider


def get_vapi_agent_config_provider(tenant_id: str) -> VapiAgentConfigProvider:
    """
    Return the VapiAgentConfigProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.vapi defines get_vapi_agent_config_provider()
    returning an instance of VapiAgentConfigProvider.
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.vapi"
    mod = _import_tenant_module(module_path, tenant_id, "VAPI agent config provider")
    get_provider = getattr(mod, "get_vapi_agent_config_provider", None)
    if get_provider is None:
        raise ValueError(
            f"Module {module_path} must define get_vapi_agent_config_provider()"
        )
    provider = get_provider()
    if not isinstance(provider, VapiAgentConfigProvider):
        raise TypeError(
            f"get_vapi_agent_config_provider() from {module_path} must return a VapiAgentConfigProvider"
        )
    return provider


def get_workflow_tools_provider(tenant_id: str) -> WorkflowToolsProvider:
    """
    Return the WorkflowToolsProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.workflow_tools defines get_workflow_tools_provider()
    returning an instance of WorkflowToolsProvider.
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.workflow_tools"
    mod = _import_tenant_module(module_path, tenant_id, "workflow tools provider")
    get_provider = getattr(mod, "get_workflow_tools_provider", None)
    if get_provider is None:
        raise ValueError(
            f"Module {module_path} must define get_workflow_tools_provider()"
        )
    provider = get_provider()
    if not isinstance(provider, WorkflowToolsProvider):
        raise TypeError(
            f"get_workflow_tools_provider() from {module_path} must return a WorkflowToolsProvider"
        )
    return provider


def get_text_processing_provider(tenant_id: str) -> TextProcessingProvider:
    """
    Return the TextProcessingProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.text_processing defines get_text_processing_provider()
    returning an instance of TextProcessingProvider.
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.text_processing"
    mod = _import_tenant_module(module_path, tenant_id, "text processing provider")
    get_provider = getattr(mod, "get_text_processing_provider", None)
    if get_provider is None:
        raise ValueError(
            f"Module {module_path} must define get_text_processing_provider()"
        )
    provider = get_provider()
    if not isinstance(provider, TextProcessingProvider):
        raise TypeError(
            f"get_text_processing_provider() from {module_path} must return a TextProcessingProvider"
        )
    return provider


def get_tenant_config_provider(tenant_id: str) -> TenantConfigProvider:
    """
    Return the TenantConfigProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.config defines get_tenant_config_provider()
    returning an instance of TenantConfigProvider.
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.config"
    mod = _import_tenant_module(module_path, tenant_id, "tenant config provider")
    get_provider = getattr(mod, "get_tenant_config_provider", None)
    if get_provider is None:
        raise ValueError(
            f"Module {module_path} must define get_tenant_config_provider()"
        )
    provider = get_provider()
    if not isinstance(provider, TenantConfigProvider):
        raise TypeError(
            f"get_tenant_config_provider() from {module_path} must return a TenantConfigProvider"
        )
    return provider


def get_user_seeder_provider(tenant_id: str) -> UserSeederProvider:
    """
    Return the UserSeederProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.user_seeder defines get_user_seeder_provider()
    returning an instance of UserSeederProvider.
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.user_seeder"
    mod = _import_tenant_module(module_path, tenant_id, "user seeder provider")
    get_provider = getattr(mod, "get_user_seeder_provider", None)
    if get_provider is None:
        raise ValueError(f"Module {module_path} must define get_user_seeder_provider()")
    provider = get_provider()
    if not isinstance(provider, UserSeederProvider):
        raise TypeError(
            f"get_user_seeder_provider() from {module_path} must return a UserSeederProvider"
        )
    return provider


def get_notification_provider(tenant_id: str) -> NotificationProvider:
    """
    Return the NotificationProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.notifications defines get_notification_provider()
    returning an instance of NotificationProvider.
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.notifications"
    mod = _import_tenant_module(module_path, tenant_id, "notification provider")
    get_provider = getattr(mod, "get_notification_provider", None)
    if get_provider is None:
        raise ValueError(
            f"Module {module_path} must define get_notification_provider()"
        )
    provider = get_provider()
    if not isinstance(provider, NotificationProvider):
        raise TypeError(
            f"get_notification_provider() from {module_path} must return a NotificationProvider"
        )
    return provider


def get_workflow_provider(tenant_id: str) -> WorkflowProvider:
    """
    Return the WorkflowProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.workflow defines get_workflow_provider()
    returning an instance of WorkflowProvider.
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.workflow"
    mod = _import_tenant_module(module_path, tenant_id, "workflow provider")
    get_provider = getattr(mod, "get_workflow_provider", None)
    if get_provider is None:
        raise ValueError(f"Module {module_path} must define get_workflow_provider()")
    provider = get_provider()
    if not isinstance(provider, WorkflowProvider):
        raise TypeError(
            f"get_workflow_provider() from {module_path} must return a WorkflowProvider"
        )
    return provider


def get_structured_loader_config_provider(tenant_id: str):
    """
    Return the StructuredLoaderConfigProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.structured_loader defines
    get_structured_loader_config_provider() returning an instance of
    StructuredLoaderConfigProvider.
    """
    from libs.tenant_contract.structured_loader import StructuredLoaderConfigProvider

    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.structured_loader"
    mod = _import_tenant_module(
        module_path, tenant_id, "structured loader config provider"
    )
    get_provider = getattr(mod, "get_structured_loader_config_provider", None)
    if get_provider is None:
        raise ValueError(
            f"Module {module_path} must define get_structured_loader_config_provider()"
        )
    provider = get_provider()
    if not isinstance(provider, StructuredLoaderConfigProvider):
        raise TypeError(
            f"get_structured_loader_config_provider() from {module_path} "
            f"must return a StructuredLoaderConfigProvider"
        )
    return provider


def get_session_search_provider(tenant_id: str | None):
    """
    Return the SessionSearchProvider for the given tenant_id.

    Convention: libs.tenant_configs.<tenant_id>.session_search defines
    get_session_search_provider() returning an instance of SessionSearchProvider.

    Unlike the other resolvers, this one has a built-in default: a tenant with no
    session_search module (or an empty tenant_id) falls back to the OpenSearch
    backend — the original, pre-Postgres behavior — so existing tenants are
    unaffected and only opted-in tenants (e.g. ClientA) use a custom backend.
    """
    from libs.tenant_contract.session_search import SessionSearchProvider

    def _fallback():
        from libs.search.default_session_search import OpenSearchSessionSearchProvider

        return OpenSearchSessionSearchProvider()

    normalized = str(tenant_id or "").strip().lower()
    if not normalized:
        return _fallback()
    normalized = resolve_tenant_alias(normalized)

    module_path = f"libs.tenant_configs.{normalized}.session_search"
    try:
        mod = _import_tenant_module(module_path, normalized, "session search provider")
    except LookupError:
        return _fallback()

    get_provider = getattr(mod, "get_session_search_provider", None)
    if get_provider is None:
        raise ValueError(
            f"Module {module_path} must define get_session_search_provider()"
        )
    provider = get_provider()
    if not isinstance(provider, SessionSearchProvider):
        raise TypeError(
            f"get_session_search_provider() from {module_path} "
            f"must return a SessionSearchProvider"
        )
    return provider


def get_hcp_directory_provider(tenant_id: str) -> HCPDirectoryProvider:
    """
    Return the HCPDirectoryProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.hcp_directory defines
    get_hcp_directory_provider() returning an instance of HCPDirectoryProvider.
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.hcp_directory"
    mod = _import_tenant_module(module_path, tenant_id, "HCP directory provider")
    get_provider = getattr(mod, "get_hcp_directory_provider", None)
    if get_provider is None:
        raise ValueError(
            f"Module {module_path} must define get_hcp_directory_provider()"
        )
    provider = get_provider()
    if not isinstance(provider, HCPDirectoryProvider):
        raise TypeError(
            f"get_hcp_directory_provider() from {module_path} "
            f"must return a HCPDirectoryProvider"
        )
    return provider


def get_smart_routing_provider(tenant_id: str) -> SmartRoutingProvider:
    """
    Return the SmartRoutingProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.smart_routing defines
    get_smart_routing_provider() returning an instance of SmartRoutingProvider.

    Raises LookupError if the tenant ships no smart_routing module
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.smart_routing"
    mod = _import_tenant_module(module_path, tenant_id, "smart routing provider")
    get_provider = getattr(mod, "get_smart_routing_provider", None)
    if get_provider is None:
        raise ValueError(
            f"Module {module_path} must define get_smart_routing_provider()"
        )
    provider = get_provider()
    if not isinstance(provider, SmartRoutingProvider):
        raise TypeError(
            f"get_smart_routing_provider() from {module_path} "
            f"must return a SmartRoutingProvider"
        )
    return provider


def get_alerts_source_provider(tenant_id: str) -> AlertSourceProvider:
    """
    Return the AlertSourceProvider for the given tenant_id.
    Convention: libs.tenant_configs.<tenant_id>.alerts defines
    get_alerts_source_provider() returning an instance of AlertSourceProvider.

    Raises LookupError if the tenant ships no alerts module.
    """
    tenant_id = _require_tenant_id(tenant_id)
    module_path = f"libs.tenant_configs.{tenant_id}.alerts"
    mod = _import_tenant_module(module_path, tenant_id, "alerts source provider")
    get_provider = getattr(mod, "get_alerts_source_provider", None)
    if get_provider is None:
        raise ValueError(
            f"Module {module_path} must define get_alerts_source_provider()"
        )
    provider = get_provider()
    if not isinstance(provider, AlertSourceProvider):
        raise TypeError(
            f"get_alerts_source_provider() from {module_path} "
            f"must return an AlertSourceProvider"
        )
    return provider
