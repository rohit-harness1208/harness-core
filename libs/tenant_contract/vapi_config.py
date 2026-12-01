"""
Abstract interfaces for VAPI agent config and tool definitions. Used by VAPI proxy and agent config.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from libs.logging.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class S2SCallConfig:
    """One evaluated flag decision shared by every component of a voice call."""

    options: Optional[Dict[str, Any]]

    @classmethod
    def resolve(
        cls, tenant_id: str, user_email: Optional[str], call_type: str
    ) -> "S2SCallConfig":
        from libs.feature_flagging.feature_flagging import get_s2s_pipeline_config

        options = get_s2s_pipeline_config(tenant_id, user_email, call_type)
        return cls(dict(options) if options is not None else None)


class VapiToolsProvider(ABC):
    """Returns VAPI tool definitions (voice and/or post-call) with server URLs."""

    @abstractmethod
    def get_tools(self, tenant_id: str) -> List[Dict[str, Any]]:
        """Return list of VAPI tool definitions for voice assist."""
        ...

    def get_tools_for_persona(
        self,
        tenant_id: str,
        persona: Optional[str] = None,
        tam_user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return persona-filtered voice tools when a tenant supports filtering.

        ``tam_user_id`` is the rep opening the call, for a tenant that scopes the tool list by
        who they are; the caller offers it only to a provider that declares it.
        """
        return self.get_tools(tenant_id)

    @abstractmethod
    def get_post_call_tools(
        self,
        tenant_id: str,
        sub_ta: Optional[str] = None,
        user_role: Optional[str] = None,
        pre_selected_context: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return list of VAPI tool definitions for post-call.

        ``sub_ta`` is the persona_mapping.sub_ta for the rep triggering the
        post-call session; providers may use it to scope which tools the
        model sees (e.g. heme-only tools). ``None`` preserves the tenant's
        default post-call tool set.
        ``user_role`` is the persona code (e.g. 'MSL', 'OS', 'KAM'); providers
        may use it to tailor tool messages (e.g. MSLs have no target list).
        ``pre_selected_context`` is the rep's pre-picked HCP/HCO (same shape
        as ``post_call_agent_config._format_pre_selected_context``'s input);
        providers may use it to personalize a lookup tool's spoken filler
        (e.g. naming who/where instead of a generic "let me look that up")
        since the name is already known. ``None`` when there's nothing
        pre-picked, or when a scheduled-CRM briefing takes priority instead.
        """
        ...

    async def resolve_pre_selected_context(
        self,
        tenant_id: str,
        user_id: str,
        pre_selected_context: Dict[str, Any],
    ) -> Optional[List[Dict[str, Any]]]:
        """Eagerly resolve a rep's pre-picked HCP(s)/HCO server-side, before
        the voice call connects, into the same ready-to-embed text the
        equivalent post-call lookup tool(s) would otherwise return live
        mid-conversation — letting the caller skip those live tool calls
        entirely and bake the facts straight into the system prompt instead
        of leaving the rep waiting through an audible lookup gap.

        Returns a list of 0–2 entries — an hcp resolution and/or an hco
        resolution, each independent of the other (an explicitly-picked
        account is the rep-confirmed meeting location, not necessarily the
        same as any picked HCP's own default registered site, so both are
        resolved when present rather than one silently dropping the other).
        ``None``/``[]`` means nothing resolved.

        Each entry is ``{"tool_name", "tool_args", "context"}`` — the
        name/args of the tool that WOULD have been called live, plus its
        result text — not just the context text alone, so the caller can
        later synthesize an equivalent tool-call/tool-result message pair for
        post-call extraction (which only trusts an hcp/site id found in a
        real tool-result message; skipping the live call would otherwise
        silently break that downstream verification) for EACH entry.

        Non-abstract: not every tenant needs this optimization, and it's not
        required for pre_selected_context to work at all — the default here
        (returning ``None``) simply means "no eager resolution for this
        tenant", which callers treat identically to a failed/no-match lookup:
        fall back to instructing the model to call the tool live once the
        conversation starts.
        """
        return None


class VapiAgentConfigProvider(ABC):
    """Returns keyterm, agent name, voice, replacements, chunk_plan for VAPI agent config."""

    @abstractmethod
    def get_keyterm(self, tenant_id: str, sub_ta: Optional[str] = None) -> List[str]:
        """Return keyterm list for transcriber.

        ``sub_ta`` is the rep's persona_mapping brand sleeve (e.g.
        'lung'/'bladder'/'heme'); providers may use it to scope the keyterm
        list to that brand. ``None`` returns the tenant's full keyterm set.
        """
        ...

    def get_dictation_keyterms(self, tenant_id: str) -> List[str]:
        """Vocabulary for uploaded dictation clips without voice-call context."""
        return self.get_keyterm(tenant_id)

    @abstractmethod
    def get_agent_name(self, tenant_id: str, session_type: str) -> str:
        """Return agent display name. session_type is 'voice' or 'post_call'."""
        ...

    @abstractmethod
    def get_voice_id(self, tenant_id: str) -> str:
        """Return 11labs (or other) voice ID."""
        ...

    @abstractmethod
    def get_replacements(self, tenant_id: str) -> List[Dict[str, Any]]:
        """Return pronunciation replacements for chunk_plan."""
        ...

    @abstractmethod
    def get_chunk_plan(self, tenant_id: str) -> Dict[str, Any]:
        """Return chunk_plan (formatPlan with replacements, formattersEnabled)."""
        ...

    @abstractmethod
    def get_transcriber(
        self,
        tenant_id: str,
        sub_ta: Optional[str] = None,
        user_email: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return transcriber config dict (provider, model, language, keyterms, etc.).

        ``sub_ta`` is the rep's brand sleeve; providers may use it to scope the
        transcriber's keyterm list. ``None`` returns the tenant's full keyterm set.
        """
        ...

    @abstractmethod
    def get_model_config(
        self, tenant_id: str, system_prompt: str, tools: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Return model config dict (provider, model, temperature, systemPrompt, tools, etc.)."""
        ...

    @abstractmethod
    def get_voice(self, tenant_id: str) -> Dict[str, Any]:
        """Return voice config dict (provider, voiceId, stability, chunkPlan, fallbackPlan, etc.)."""
        ...

    def use_custom_voice_for_assist(self, tenant_id: str) -> bool:
        """If True, the voice-assist (pre-call) agent uses this provider's
        get_voice() and get_transcriber() instead of the hardcoded 11labs /
        Deepgram defaults in assist_agent_config.py. Default False preserves
        existing behavior for tenants that have not opted in."""
        return False

    def get_realtime_config(
        self,
        tenant_id: str,
        user_email: Optional[str] = None,
        call_type: str = "pre_call",
        s2s_config: Optional[S2SCallConfig] = None,
    ) -> Dict[str, Any]:
        """Return the config["realtime"] block that activates voice-vendor's
        GPT-Realtime-2 pipeline (see acme-voice-infra's realtime_provider.py).
        Empty dict means this call does not use it.

        Driven by the S2S flag for ``call_type`` (pre_call/post_call),
        ``s2s_pipeline_<call_type>_<tenant>``; the combined legacy flag is ignored
        (see feature_flagging.get_s2s_pipeline_config): present only for a user
        it is switched on for AND whose flag ``config`` selects
        ``"pipeline": "realtime"``. Mutually exclusive with get_gpt_live_config,
        which returns {} in that case. Shared here (not per-tenant) since every
        tenant wants identical behavior today — override per-tenant only if
        that changes.
        """
        decision = s2s_config or S2SCallConfig.resolve(tenant_id, user_email, call_type)
        s2s = decision.options
        if s2s is None:
            logger.info(
                f"[realtime] off: s2s_pipeline not enabled tenant_id={tenant_id!r}"
            )
            return {}
        if s2s.get("pipeline") != "realtime":
            return {}
        logger.info(f"[realtime] on tenant_id={tenant_id!r}")
        return {
            "enabled": True,
            "mode": "audio",
            "model": "gpt-realtime-2.1",
            "turnEagerness": "high",
            "voice": "marin",
            "parallelToolCalls": False,
            "useTranscriberForDisplay": True,
        }

    def get_gpt_live_config(
        self,
        tenant_id: str,
        user_email: Optional[str] = None,
        call_type: str = "pre_call",
        s2s_config: Optional[S2SCallConfig] = None,
    ) -> Dict[str, Any]:
        """Return the config["gptLive"] block that activates voice-vendor's
        native GPT-Live S2S pipeline (see acme-voice-infra's
        gpt_live_provider.py). Empty dict means classic STT -> LLM -> TTS.

        Driven by the S2S flag for ``call_type`` (pre_call/post_call),
        ``s2s_pipeline_<call_type>_<tenant>``; the combined legacy flag is ignored
        (see feature_flagging.get_s2s_pipeline_config). It is opt-in and
        fails closed: present only for a user the flag is switched on for,
        unless its ``config`` selects ``"pipeline": "realtime"`` instead.

        Shared here (not per-tenant) since every tenant wants identical
        behavior today — override per-tenant only if that changes.
        """
        decision = s2s_config or S2SCallConfig.resolve(tenant_id, user_email, call_type)
        s2s = decision.options
        if s2s is None:
            logger.info(
                f"[gptLive] off: s2s_pipeline not enabled tenant_id={tenant_id!r}"
            )
            return {}
        if s2s.get("pipeline") == "realtime":
            return {}
        logger.info(f"[gptLive] on tenant_id={tenant_id!r}")
        return {
            "enabled": True,
            "model": "gpt-live-1",
            "voice": "marin",
            "toolChoice": "auto",
            "parallelToolCalls": False,
        }

    def get_post_call_message_plan(self) -> Dict[str, Any]:
        """Return messagePlan for post-call agent. Override per-tenant if needed."""
        return {
            "idleMessages": [
                "Are you still there?",
                "Can I help you with anything else?",
            ],
            "idleTimeoutSeconds": 20,
            "idleMessageMaxSpokenCount": 2,
            "idleMessageResetCountOnUserSpeechEnabled": True,
        }
