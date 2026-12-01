"""
Abstract interfaces (contract) for provider implementations.
Implementations live outside this package; core code depends only on these interfaces.
"""

from libs.tenant_contract.column_mapping import ColumnMappingProvider
from libs.tenant_contract.config import TenantConfigProvider
from libs.tenant_contract.data_sync import DataSyncAdapter
from libs.tenant_contract.hcp_directory import HCPDirectoryProvider
from libs.tenant_contract.notifications import NotificationProvider
from libs.tenant_contract.prompts import PromptProvider
from libs.tenant_contract.registry import (
    get_hcp_directory_provider,
    get_notification_provider,
    get_prompt_provider,
    get_session_search_provider,
    get_smart_routing_provider,
    get_structured_loader_config_provider,
    get_tenant_config_provider,
    get_text_processing_provider,
    get_vapi_agent_config_provider,
    get_vapi_tools_provider,
    get_workflow_provider,
    get_workflow_tools_provider,
)
from libs.tenant_contract.session_search import (
    SearchUnavailableError,
    SessionSearchProvider,
)
from libs.tenant_contract.smart_routing import SmartRoutingProvider
from libs.tenant_contract.structured_loader import (
    StructuredLoaderConfig,
    StructuredLoaderConfigProvider,
)
from libs.tenant_contract.text_processing import TextProcessingProvider
from libs.tenant_contract.vapi_config import VapiAgentConfigProvider, VapiToolsProvider
from libs.tenant_contract.workflow import WorkflowProvider
from libs.tenant_contract.workflow_tools import WorkflowToolsProvider

__all__ = [
    "TenantConfigProvider",
    "HCPDirectoryProvider",
    "NotificationProvider",
    "PromptProvider",
    "TextProcessingProvider",
    "WorkflowProvider",
    "WorkflowToolsProvider",
    "VapiToolsProvider",
    "VapiAgentConfigProvider",
    "DataSyncAdapter",
    "ColumnMappingProvider",
    "StructuredLoaderConfig",
    "StructuredLoaderConfigProvider",
    "SearchUnavailableError",
    "SessionSearchProvider",
    "SmartRoutingProvider",
    "get_hcp_directory_provider",
    "get_notification_provider",
    "get_prompt_provider",
    "get_session_search_provider",
    "get_smart_routing_provider",
    "get_structured_loader_config_provider",
    "get_tenant_config_provider",
    "get_text_processing_provider",
    "get_vapi_tools_provider",
    "get_vapi_agent_config_provider",
    "get_workflow_provider",
    "get_workflow_tools_provider",
]
