from typing import Dict, Literal

from pydantic import BaseModel, field_validator


class CallIdResponse(BaseModel):
    """Response model for call ID storage"""

    status: str
    message: str
    result: Dict[str, str]


class CallIdRequest(BaseModel):
    """Request model for storing call ID"""

    call_id: str
    session_id: str


class AssistantConfigRequest(BaseModel):
    """Request model for assistant configuration"""

    session_type: Literal["voice", "post_call"]

    @field_validator("session_type")
    @classmethod
    def validate_session_type(cls, v: str) -> str:
        """Validate that session_type is either 'voice' or 'post_call'"""
        if v not in ["voice", "post_call"]:
            raise ValueError("Invalid session type - must be 'voice' or 'post_call'")
        return v
