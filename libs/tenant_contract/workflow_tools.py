"""
Abstract interface for workflow (chat) agent tools. Used by libs/workflow/agent.py and workflow route handlers.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class WorkflowToolsProvider(ABC):
    """Returns the list of tools for the chat agent (LangChain/LangGraph tools) and by-name lookup for route handlers."""

    @abstractmethod
    def get_workflow_tools(self, tenant_id: str) -> List[Any]:
        """
        Return list of tools bound to the chat agent (LangChain/LangGraph tools).
        """
        ...

    def get_workflow_tools_for_persona(
        self,
        tenant_id: str,
        persona: Optional[str] = None,
        provider_user_id: Optional[str] = None,
    ) -> List[Any]:
        """Return persona-filtered workflow tools when a tenant supports filtering.

        ``persona`` is whatever the caller already knows — some tenants resolve a
        persona code from their selected-user context. ``provider_user_id`` is the
        authenticated rep, offered so a tenant whose scoping needs more than a
        persona CODE can resolve it itself: clienta's pre-call tier needs the persona
        AND the rep's sleeve, which only a ``persona_mapping`` lookup gives. Both
        are optional and default to None, so a provider that ignores them keeps
        the unfiltered tool set.
        """
        return self.get_workflow_tools(tenant_id)

    @abstractmethod
    def get_tool_by_name(self, tenant_id: str, tool_name: str) -> Optional[Any]:
        """
        Return the tool instance for the given tool name.
        Used by workflow route handlers to invoke the correct tenant-specific tool.
        """
        ...

    @abstractmethod
    def get_tool_name(self, tool_id: str) -> Optional[str]:
        """
        Return the LangChain tool name for the given route slug (tool_id), or None if unknown.
        Tenant-specific mapping lives in the provider.
        """
        ...

    @abstractmethod
    def build_tool_args(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Build the args dict for tool.ainvoke() from VAPI request arguments and metadata.
        Tenant-specific (e.g. which metadata fields to inject).
        """
        ...
