"""
Abstract interface for prompt generation. Used by workflow agent and VAPI proxy.
"""

from abc import ABC, abstractmethod
from typing import List, Optional


class PromptProvider(ABC):
    """Provides system, assist, post-call, and conversation summary prompts. Used by workflow agent and VAPI proxy."""

    @abstractmethod
    def get_system_prompt(
        self,
        provider_user_id: str,
        tenant_id: str,
        source: Optional[str] = None,
    ) -> str:
        """Return system prompt for the chat agent."""
        ...

    @abstractmethod
    def get_assist_prompt(
        self,
        tam_user_id: str,
        tenant_id: str,
        summary_until_last_run: Optional[str] = None,
    ) -> str:
        """Return assist (voice) prompt."""
        ...

    @abstractmethod
    async def get_post_call_prompt(
        self,
        tam_user_id: str,
        tenant_id: str,
        user_role: Optional[str] = None,
        selected_sub_ta: Optional[str] = None,
    ) -> "str | tuple[str, str]":
        """Return post-call note capture prompt.

        Implementations may return either:
          - a plain ``str`` (the system prompt only), or
          - a ``tuple[str, str]`` of ``(system_prompt, prompt_variant)`` so
            callers can persist the variant name (e.g.
            ``"post_call_lung_full_free_flow"``) for downstream analytics.

        Callers must handle both return shapes.
        """
        ...

    @abstractmethod
    def get_conversation_summary_prompt(
        self,
        conversation_events: List,
        name_of_rep: Optional[str],
        tenant_id: str,
        persona: Optional[str] = None,
        activity_options: Optional[List[dict]] = None,
    ) -> str:
        """Return prompt for generating conversation summaries from post-call transcript."""
        ...

    @abstractmethod
    def get_post_call_summary_model(self):
        """Return the Pydantic model class for parsing post-call conversation summary LLM output (e.g. ConversationSummary)."""
        ...
