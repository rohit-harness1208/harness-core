"""The turn's context: who asks, for whom, in which session.

``AgentContext`` holds what the old ``HarnessAgent`` kept on itself for a run
(its constructor's arguments, the resolved persona, the input messages and the
turn's timer). ``StructuredDataRefresh`` is the client's socket for the chat's
data-freshness rows (copied from the old orchestration extension points).
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


@dataclasses.dataclass
class AgentContext:
    """One turn's context, built by ``context.builder.build_context``."""

    session_id: str
    thread_id: str
    tenant_id: str
    session_type: str = "text"
    run_id: Optional[str] = None
    user_id: Optional[str] = None
    provider_user_id: Optional[str] = None
    user_role: Optional[str] = None
    user_email: Optional[str] = None
    persona: Optional[str] = None
    source: Optional[str] = None
    client_system_prompt: Optional[str] = None
    session_metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)
    existing_messages: List[Any] = dataclasses.field(default_factory=list)
    # The turn's input conversation (LangChain messages: history + the new one),
    # set when the turn starts.
    messages: List[Any] = dataclasses.field(default_factory=list)
    # Tools whose results are numbered document sources: the session's bound
    # ones and the rest of the client's (a prior turn's results count too).
    document_sources: frozenset = frozenset()
    # The turn's latency clock (``runtime.base.TurnTimer``).
    timer: Any = None

    @property
    def run_config(self) -> dict:
        """The LangGraph config of this turn (its checkpointer thread)."""
        return {"configurable": {"thread_id": self.thread_id}}


class StructuredDataRefresh(ABC):
    """The client's rows for the chat's data-freshness ("Information") modal.

    Core asks the tenant's pack for this point after each chat run and publishes
    what ``build_structured_data_metadata`` returns as the ``StructuredDataLogs``
    event. A client that does not register it gets core's generic refresh-log
    rows, as a tenant without the old ``structured_data_refresh_metadata``
    module did.

    Replaces core's by-path import of the old per-tenant
    ``structured_data_refresh_metadata`` module (whose
    ``build_structured_data_metadata`` function this method is). Core passes
    ``provider_user_id``, ``tenant_id``, ``persona`` and
    ``include_tenant_config`` by keyword, and ``session_id`` only when the
    implementation's signature declares it (as the old call did per module).
    """

    @abstractmethod
    def build_structured_data_metadata(
        self,
        provider_user_id: str,
        tenant_id: str,
        persona: Optional[str] = None,
        include_tenant_config: bool = True,
    ) -> List[Dict[str, Any]]:
        """Rows ``{"doc_id", "display_name", "refresh_log": {...}}`` for the modal."""
        ...


__all__ = ["AgentContext", "StructuredDataRefresh"]
