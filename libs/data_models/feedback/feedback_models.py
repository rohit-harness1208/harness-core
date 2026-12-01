import uuid
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class FeedbackObject(BaseModel):
    """Feedback object for conversation events"""

    id: str
    sentiment: Literal["POSITIVE", "NEGATIVE"]


class FeedbackRequest(BaseModel):
    """Request model for creating feedback"""

    sentiment: Literal["POSITIVE", "NEGATIVE"]
    message_id: Optional[str] = None
    session_id: str
    comment: Optional[str] = None
    message: Optional[str] = None


class FeedbackResponse(BaseModel):
    """Response model for feedback operations"""

    id: str
    sentiment: Literal["POSITIVE", "NEGATIVE"]
    message_id: Optional[str] = None
    session_id: str
    user_id: str
    comment: Optional[str] = None
    message: Optional[str] = None
    created_at: int


class Feedback(BaseModel):
    """Main feedback data model"""

    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sentiment: Literal["POSITIVE", "NEGATIVE"]
    message_id: Optional[str] = Field(None, alias="messageId")
    session_id: str = Field(alias="sessionId")
    user_id: str = Field(alias="userId")
    comment: Optional[str] = None
    message: Optional[str] = None
    created_at: int = Field(alias="createdAt")
