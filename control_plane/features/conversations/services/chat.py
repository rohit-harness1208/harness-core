"""``Chat``: the one door to chat turns for routes and other features.

Was the orchestration feature's ``Orchestration`` (its chat half; the voice
tool calls moved to ``Voice``). Same calls.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from control_plane.features.conversations.services.chat_turn import session_store
from control_plane.features.conversations.services.session_title import (
    generate_and_save_session_title,
)
from control_plane.features.conversations.services.workflow import WorkflowService


class Chat:
    """Start chat turns, read their streams, name sessions."""

    @property
    def streaming_bus(self) -> Any:
        """The process's session store (SSE subscribe; drained on shutdown)."""
        return session_store()

    # ---------- chat turns and their streams ----------

    async def execute_streaming(self, **request: Any):
        return await WorkflowService.execute_streaming(**request)

    async def validate_session_access(self, session_id: str, user_id: str) -> bool:
        return await WorkflowService.validate_session_access(session_id, user_id)

    async def stream_status(self, session_id: str, run_id: str):
        return await WorkflowService.get_session_stream_status(session_id, run_id)

    async def past_events(self, session_id: str, run_id: Optional[str]):
        return await WorkflowService.get_past_event_for_session(session_id, run_id)

    # ---------- titles ----------

    async def generate_session_title(
        self,
        session_id: str,
        messages: List[Dict],
        llm=None,
        terminology: str = "",
    ) -> Optional[str]:
        return await generate_and_save_session_title(
            session_id, messages, llm=llm, terminology=terminology
        )


__all__ = ["Chat"]
