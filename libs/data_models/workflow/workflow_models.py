from typing import Annotated, Any, Dict, List, Optional, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from libs.data_models.alerts.alert_models import AlertSummary

# Data source mapping dictionary
DATA_SOURCE_MAPPING = {
    "dim_site": "Site MDM Master",
    "dim_hcp": "HCP MDM Master",
    "dim_tam": "TAM Master",
    "fact_nba": "Next Best Action",
    "fact_hcp_interactions": "CRM interactions",
    "fact_hcp_publications": "HCP Publications",
    "fact_sales": "IQVIA Sales",
    "target_list": "Target List",
}


class AgentState(TypedDict):
    """The state of the agent."""

    messages: Annotated[Sequence[BaseMessage], add_messages]


class PolarisAgentState(TypedDict):
    """State for the skill-based Polaris agent."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    loaded_skills: List[str]
    turn_count: int
    critique_iterations: int
    last_critique_verdict: Optional[str]
    schema_manifest_hash: Optional[str]


class Document(BaseModel):
    id: str
    title: str
    path: str
    page_number: int
    source_id: int
    display_name: Optional[str] = None


class CodeExecution(BaseModel):
    code: str
    summary: str
    one_line_summary: str
    execution_result: str
    code_steps: List[str]


class WorkflowConfig(BaseModel):
    session_id: Optional[str] = None
    session_type: Optional[str] = None
    user_id: Optional[str] = None
    user_role: Optional[str] = None
    thread_id: Optional[str] = None


class RunData(BaseModel):
    run_id: str
    timestamp: str
    run_type: str
    call_id: Optional[str] = None
    thread_id: str
    messages: list
    summary_upto_this_run: str
    external_voice_tool_call_id: Optional[str]


class SessionIntegrations(BaseModel):
    type: str
    marketplace: str
    status: str
    display_name: str
    message: str
    # Set when this session's CRM call was actually logged/finalized from a
    # DIFFERENT Harness session sharing the same external_call_id (e.g. the rep
    # re-opened the same planned call from a second session). Kept separate
    # from `message` (used for the plain unavailable/status copy) so the
    # frontend can render this as a distinct floating warning with a link to
    # `duplicate_session_id`, rather than folding it into the regular message.
    warning: Optional[str] = None
    duplicate_session_id: Optional[str] = None


class ConstructSessionIntegration(BaseModel):
    session_type: str
    hcp_mdm_id: Optional[str] = None
    hcp_site_id: Optional[str] = None
    hcp_corp_id: Optional[str] = None
    mode_of_interaction: Optional[str] = None


class WorkflowResponse(BaseModel):
    session_id: str
    session_start_type: str
    provider_user_id: Optional[str]
    user_id: str
    user_role: str
    runs: List[RunData]
    conversation_summary: Optional[Dict] = None
    msl_insights: Optional[Dict] = None
    created_at: Optional[int]
    updated_at: Optional[int]
    integrations: Optional[List[SessionIntegrations]]
    can_edit_conversation_summary: bool = False
    hcp: List[str] = []
    account: List[str] = []
    alerts: Optional[List[AlertSummary]] = None
    """Reserved for the Alerts session-history join. Always None today:
    SessionService.get_session_by_id no longer pulls the tenant's alert
    source, so session detail never depends on that upstream API. The field
    is kept so the response contract is unchanged for clients."""


class MessageRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    session_type: Optional[str] = None
    thread_id: Optional[str] = None
    tam_user_id: Optional[str] = None
    source: Optional[str] = None
    # The HCP/account the rep opened this pre-call session from (a directory
    # flashcard). Shape: {"hcps": [{"hcp_name", "provider_user_id"}],
    # "hco": {"hco_name"}} — the same payload the voice path already carries in
    # /call/web's assistant.metadata, so one prompt builder serves both.
    #
    # Sent with the OPENING message only, which is what keeps the focus scoped to
    # the turn that needs it: the rep can ask about a different HCP next turn
    # without the agent still being pinned to the card they came from.
    #
    # NOTE: named explicitly rather than accepting a generic ``metadata`` dict. The
    # FE already posts metadata:{latitude,longitude} in this body, which pydantic
    # drops today because no such field exists — chat location arrives via the
    # X-Device-Latitude/Longitude headers instead. A generic field here would
    # silently promote those body coords into a second, competing location source.
    pre_selected_context: Optional[Dict[str, Any]] = None
    # The frontend's design system for the self-extending agent (adaptive
    # runtime): {name, tokens, components: [{name, props}], rules}. Contract:
    # control_plane/agent/adaptive/CONTRACT.md. Ignored by other runtimes.
    design_system: Optional[Dict[str, Any]] = None


class MessageResponse(BaseModel):
    session_id: str
    session_start_type: str
    user_id: str
    user_role: str
    runs: List[RunData]


class ConversationHistoryResponse(BaseModel):
    thread_id: str
    messages: list
    total_count: int


class ToolCallFunction(BaseModel):
    """Tool call function model"""

    arguments: Dict[str, str]


class ToolCall(BaseModel):
    """Tool call model"""

    id: str
    function: ToolCallFunction


class AssistantMetadata(BaseModel):
    """Assistant metadata model"""

    sessionId: str
    userId: str


class Assistant(BaseModel):
    """Assistant model"""

    metadata: AssistantMetadata


class AnalysisMessage(BaseModel):
    """Message model for analysis requests"""

    toolCallList: List[ToolCall]
    assistant: Assistant


class AnalysisRequest(BaseModel):
    """Request model for analysis processing"""

    message: AnalysisMessage


class AnalysisResponse(BaseModel):
    """Response model for analysis processing"""

    status: str
    session_id: str
    run_id: str
    message: str
    tool_call_id: str
