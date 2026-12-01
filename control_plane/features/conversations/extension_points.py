"""What a client pack plugs into conversations (exported through sdk).

``SessionWorkflow``: the client's post-save session work (titles, summaries,
feature extraction, compliance review). Copied from
``libs/tenant_contract/workflow.py`` (class name changed, methods unchanged).
Core asks the deployment's (or the named tenant's) pack for it through
``client_extensions(tenant).get(...)``.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple


class SessionWorkflow(ABC):
    """
    Encapsulates tenant-specific post-call and session workflow logic.
    Each tenant implements its own prompts, LLM models, and field extraction.
    """

    @abstractmethod
    async def generate_and_save_conversation_summary(
        self,
        session_id: str,
        transcript: List[Dict],
        session_type: str,
        tam_user_id: Optional[str],
        user_id: str,
        tenant_id: str,
        raw_transcript: str = "",
        persona: Optional[str] = None,
        prompt_variant: Optional[str] = None,
        eager_tool_resolution: Optional[List[Dict]] = None,
    ) -> Tuple[Optional[List[Dict]], Optional[dict]]:
        """
        Generate a post-call conversation summary using tenant-specific logic
        and persist it to the session record.

        ``prompt_variant`` is the post-call prompt variant name surfaced by
        ``PromptProvider.get_post_call_prompt`` (e.g.
        ``"post_call_lung_full_free_flow"``). Implementations may persist it
        on the session row so dashboards can split sessions into "Open-Ended
        Prompt" vs "Standard prompt" cohorts. ``None`` means unknown / not
        tracked for this tenant.

        ``eager_tool_resolution`` is what ``VapiToolsProvider
        .resolve_pre_selected_context`` returned when the rep's pre-picked
        HCP(s)/HCO were looked up server-side before the call connected,
        skipping the live in-call tool call(s) — a list of 1–2 independent
        ``{"tool_name", "tool_args", "context"}`` entries (hcp(s) and/or hco
        each resolve on their own; an explicitly-picked account is not
        necessarily the same as any HCP's own default site, so both are
        kept when both are present), same shape used by ``eoc_processor``'s
        session_extract splice. Implementations that build a summary prompt
        from tool-result messages should fold each entry in as an equivalent
        synthetic tool result — otherwise a summary generated with no live
        tool call in the transcript has no id to read at all, and anything
        sourced from it (e.g. persisted ``hcps``/downstream feature
        extraction) comes back null despite the lookup having genuinely
        happened, just eagerly. ``None`` when nothing was eagerly resolved,
        or the tenant doesn't support the optimization — both mean "build
        the prompt from the transcript alone", identical to today's
        behavior.

        Returns a tuple of:
          - redacted_transcript: list of message dicts if redaction was applied, else None
          - feature_ctx: dict of data needed for post-save feature extraction, else None
        """
        ...

    @abstractmethod
    def generate_and_save_session_conversation_summary(
        self,
        session_id: str,
        run_id: str,
    ) -> None:
        """
        Generate a session-level conversation summary across all runs using
        tenant-specific logic and persist it to the specified run record.
        Fire-and-forget — does not raise on failure.
        """
        ...

    async def run_post_save_feature_extraction(
        self, session_id: str, run_id: str, feature_ctx: Optional[dict]
    ) -> None:
        """
        Run tenant-specific feature extraction after the run has been persisted.
        Called by eoc_processor after save_voice_call_run().
        No-op by default — override in tenants that require post-save extraction.
        """
        pass

    async def run_post_save_compliance_review(
        self,
        session_id: str,
        run_id: Optional[str],
    ) -> None:
        """
        Run an optional second-pass compliance judge over the redacted transcript
        AFTER feature extraction has finalised the PCFE row.

        Implementations typically:
          1. Read the redacted ``transcript`` + ``summary`` from
             ``post_call_feature_extractions`` for ``session_id``.
          2. Invoke a focused compliance-judge LLM with tenant-specific
             guardrails.
          3. Overwrite ``sessions.compliance_flags`` and
             ``sessions.compliance_violations`` with the verdict so the
             existing compliance dashboards reflect the second-pass result.

        Called by the feature-extraction processor immediately after
        ``run_post_save_feature_extraction``. No-op by default — override in
        tenants that ship a compliance judge (currently one client). Must
        never raise out — compliance-write failures must not break the
        post-call response path.
        """
        pass

    def get_title_llm(self):
        """
        Return a LangChain chat model for session title generation, or None
        to use the default (``session_title_default`` in
        libs/workflow/llm_models.json).

        Override in tenant providers that need a custom LLM (e.g. Azure).
        """
        return None

    async def generate_and_save_session_title(
        self,
        session_id: str,
        messages: List[Dict],
        tam_user_id: Optional[str] = None,
    ) -> Optional[str]:
        """
        Generate a session title and persist it.
        Default implementation uses the shared session_title_generator
        with the tenant's get_title_llm().
        Override in tenant providers for custom title logic.
        """
        from libs.workflow.session_title_generator import (
            generate_and_save_session_title as _generate_title,
        )

        return await _generate_title(session_id, messages, llm=self.get_title_llm())
