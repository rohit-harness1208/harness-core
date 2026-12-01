from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel


class StreamEvent(BaseModel):
    """Base streaming event model for real-time communication"""

    user: Literal["user", "assistant"]
    type: Literal[
        "start",  # Workflow execution started
        "reasoning",  # AI is reasoning/thinking
        "text",  # Regular text content
        "tool_execution",  # Tool/code execution
        "tool_execution_error",  # Tool/code execution failed; LLM will retry
        "complete",  # Workflow completed
        "error",  # Error occurred
        "heartbeat",  # Keep connection alive
    ]
    content: Optional[str] = None
    session_id: Optional[str] = None
    run_id: Optional[str] = None
    timestamp: Optional[int] = None
    message_id: Optional[str] = None
    reference_message_id: Optional[str] = None


class WorkflowStartEvent(StreamEvent):
    """Event when workflow execution starts"""

    user: Literal["assistant"] = "assistant"
    type: Literal["start"] = "start"
    content: str = "Starting workflow execution..."


class WorkflowCompleteEvent(StreamEvent):
    """Event when workflow execution completes"""

    user: Literal["assistant"] = "assistant"
    type: Literal["complete"] = "complete"


class WorkflowErrorEvent(StreamEvent):
    """Event when workflow encounters an error"""

    user: Literal["assistant"] = "assistant"
    type: Literal["error"] = "error"
    error_message: str
    error_type: Optional[str] = None


class ReasoningEvent(StreamEvent):
    """Event for AI reasoning/thinking process"""

    user: Literal["assistant"] = "assistant"
    type: Literal["reasoning"] = "reasoning"


class TextEvent(StreamEvent):
    """Event for regular text content"""

    user: Literal["assistant"] = "assistant"
    type: Literal["text"] = "text"


class ToolExecutionEvent(StreamEvent):
    """Event for tool/code execution"""

    user: Literal["assistant"] = "assistant"
    type: Literal["tool_execution"] = "tool_execution"
    tool_name: Optional[str] = None
    tool_input: Optional[Dict[str, Any]] = None
    tool_output: Optional[str] = None
    execution_status: Optional[Literal["running", "completed", "failed"]] = "running"


class ToolExecutionErrorEvent(StreamEvent):
    """Tool/code execution returned a non-zero exit. The agent loop will let
    the LLM see the failure in its history and (typically) emit a retry tool
    call. The FE uses this event to swap the spinner copy from "thinking…"
    to "retrying with corrected code…" so the long silent gap reads as
    progress, not a hang."""

    user: Literal["assistant"] = "assistant"
    type: Literal["tool_execution_error"] = "tool_execution_error"
    tool_name: Optional[str] = None
    tool_call_id: Optional[str] = None
    attempt_n: int = 1
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    exit_code: Optional[int] = None


class HeartbeatEvent(StreamEvent):
    """Heartbeat event to keep connection alive"""

    user: Literal["assistant"] = "assistant"
    type: Literal["heartbeat"] = "heartbeat"
    content: str = "heartbeat"


# Response models for streaming endpoints
class StreamingStatusResponse(BaseModel):
    """Response when starting a streaming workflow"""

    status: str
    session_id: str
    run_id: str
    message: str
    stream_url: str
    final_response: Optional[Any] = None
    metadata: Optional[Dict[str, Any]] = None
