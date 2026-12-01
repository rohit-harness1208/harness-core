"""What a caller hands the agent for one turn."""

from __future__ import annotations

import dataclasses
from typing import Any, Optional


@dataclasses.dataclass
class RunRequest:
    """One chat turn: who asks, in which session, and the new message.

    The fields are the old ``HarnessAgent`` constructor's arguments plus the
    message ``run_with_streaming`` took. ``message`` is the new user message
    (a LangChain ``HumanMessage``); ``existing_messages`` the session's stored
    history (dicts, as saved). ``user_id`` is the signed-in account (Cognito
    sub); ``provider_user_id`` the rep the session is for.
    """

    message: Any
    session_id: Optional[str] = None
    session_type: Optional[str] = None
    user_id: Optional[str] = None
    provider_user_id: Optional[str] = None
    user_role: Optional[str] = None
    thread_id: Optional[str] = None
    existing_messages: Optional[list] = None
    run_id: Optional[str] = None
    user_email: Optional[str] = None
    user_persona: Optional[str] = None
    tenant_id: Optional[str] = None
    source: Optional[str] = None
    client_system_prompt: Optional[str] = None
    session_metadata: Optional[dict] = None


__all__ = ["RunRequest"]
