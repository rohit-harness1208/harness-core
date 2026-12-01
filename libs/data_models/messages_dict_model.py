"""
Data models for messages dict format used in conversation processing
"""

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


class MessageContent(BaseModel):
    """Base message content structure"""

    type: str
    text: Optional[str] = None
    index: Optional[int] = None
    id: Optional[str] = None


class ToolCall(BaseModel):
    """Tool call structure"""

    name: str
    args: Dict[str, Any]
    id: str
    type: str = "tool_call"


class UsageMetadata(BaseModel):
    """Token usage metadata"""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    input_token_details: Optional[Dict[str, Any]] = None
    output_token_details: Optional[Dict[str, Any]] = None


class ResponseMetadata(BaseModel):
    """Response metadata from AI model"""

    id: Optional[str] = None
    created_at: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None
    model: Optional[str] = None
    object: Optional[str] = None
    service_tier: Optional[str] = None
    status: Optional[str] = None
    model_name: Optional[str] = None


class MessageData(BaseModel):
    """Base message data structure"""

    content: Union[str, List[MessageContent]]
    additional_kwargs: Dict[str, Any] = Field(default_factory=dict)
    response_metadata: ResponseMetadata = Field(default_factory=ResponseMetadata)
    type: str
    name: Optional[str] = None
    id: Optional[str] = None
    example: bool = False


class HumanMessageData(MessageData):
    """Human message specific data"""

    type: str = "human"


class AIMessageData(MessageData):
    """AI message specific data"""

    type: str = "ai"
    tool_calls: List[ToolCall] = Field(default_factory=list)
    invalid_tool_calls: List[Any] = Field(default_factory=list)
    usage_metadata: Optional[UsageMetadata] = None


class SystemMessageData(MessageData):
    """System message specific data"""

    type: str = "system"


class ToolMessageData(MessageData):
    """Tool message specific data"""

    type: str = "tool"
    tool_call_id: Optional[str] = None
    artifact: Optional[Any] = None
    status: Optional[str] = None
    extra_kwargs: Optional[Dict[str, Any]] = None


class Message(BaseModel):
    """Complete message structure"""

    type: str
    data: Union[HumanMessageData, AIMessageData, SystemMessageData, ToolMessageData]


class MessagesDict(BaseModel):
    """Complete messages dict structure - list of messages"""

    messages: List[Message] = Field(default_factory=list)

    def add_human_message(
        self, content: str, timestamp: Optional[int] = None, **kwargs
    ) -> None:
        """Add a human message to the conversation"""
        additional_kwargs = kwargs.copy()
        if timestamp:
            additional_kwargs["timestamp"] = timestamp

        message = Message(
            type="human",
            data=HumanMessageData(
                content=content,
                additional_kwargs=additional_kwargs,
                id=kwargs.get("id"),
            ),
        )
        self.messages.append(message)

    def add_ai_message(
        self, content: str, timestamp: Optional[int] = None, **kwargs
    ) -> None:
        """Add an AI message to the conversation"""
        additional_kwargs = kwargs.copy()
        if timestamp:
            additional_kwargs["timestamp"] = timestamp

        message_content = [MessageContent(type="text", text=content, index=0)]

        message = Message(
            type="ai",
            data=AIMessageData(
                content=message_content,
                additional_kwargs=additional_kwargs,
                id=kwargs.get("id"),
            ),
        )
        self.messages.append(message)

    def add_system_message(
        self, content: str, timestamp: Optional[int] = None, **kwargs
    ) -> None:
        """Add a system message to the conversation"""
        additional_kwargs = kwargs.copy()
        if timestamp:
            additional_kwargs["timestamp"] = timestamp

        message = Message(
            type="system",
            data=SystemMessageData(
                content=content,
                additional_kwargs=additional_kwargs,
                id=kwargs.get("id"),
            ),
        )
        self.messages.append(message)

    def to_list(self) -> List[Dict[str, Any]]:
        """Convert to list of dictionaries format"""
        return [message.dict() for message in self.messages]
