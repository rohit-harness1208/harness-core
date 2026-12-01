"""
Voice-assist (MSL) agent configuration. Keyterms and pronunciation replacements for voice assist.

Copied from ``libs/vapi_utils/assist_agent_config.py``. Changes: the prompt is
the client pack's (``get_extensions().get(BasePromptProvider)``), byte parity
with the old providers tested per client; the old code passed the focus and the
realtime / s2s flags only to a provider that declared them, the pack providers
take them all and a client whose prompt does not use them ignores them. Settings
(raw, old defaults) instead of env reads.
"""

from typing import Any, Dict, Optional

from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.features.voice.extension_points import (
    S2SCallConfig,
    VoiceAgentConfig,
    VoiceTools,
)
from control_plane.features.voice.services.hipaa import is_hipaa_compliance_enabled
from control_plane.features.voice.services.post_call_config import resolve_sub_ta
from control_plane.prompts.provider import BasePromptProvider
from control_plane.tenancy import client_extensions, get_extensions
from control_plane.tenancy.domain.optional_kwargs import optional_kwargs

logger = get_logger(__name__)


def _client_extensions(tenant_id: str):
    """The client's registry: the deployed client's pack (one client per
    deployment; ``tenant_id`` is the old per-call lookup key, kept for the
    callers and tests)."""
    return get_extensions()


def _prompt_provider(tenant_id: str) -> BasePromptProvider:
    """The client's prompt provider (its pack, via the registry)."""
    return _client_extensions(tenant_id).get(BasePromptProvider)


def get_assist_agent_config(
    session_id,
    user_id,
    tam_user_id,
    run_id,
    summary_until_last_run: Optional[str],
    tenant_id: str,
    user_email: Optional[str] = None,
    persona: Optional[str] = None,
    client_system_prompt: Optional[str] = None,
    pre_selected_context: Optional[Dict[str, Any]] = None,
    execution_type: Optional[str] = None,
):
    """Build voice-assist (MSL) agent config.

    ``pre_selected_context`` is the HCP/account the rep opened this call from (the
    directory flashcard's "Pre call" button), forwarded so the prompt can name them
    instead of asking. Same payload the post-call config already takes.
    """
    prompt_provider = _prompt_provider(tenant_id)
    vapi_config = client_extensions(tenant_id).get(VoiceAgentConfig)
    vapi_tools = client_extensions(tenant_id).get(VoiceTools)
    # Resolved here, not beside ``agent["realtime"]`` below, because the pipeline
    # also decides which tool-call rules the prompt carries: vox injects its own
    # tool-call-silence rule on realtime and nothing on classic. Truthiness is
    # the flag.
    s2s_config = S2SCallConfig.resolve(tenant_id, user_email, "pre_call")
    realtime_cfg = vapi_config.get_realtime_config(
        tenant_id, user_email, call_type="pre_call", s2s_config=s2s_config
    )
    # Likewise resolved up front: either S2S pipeline means the prompt needs the
    # respelling block (no TTS text stage for chunkPlan replacements to reach).
    gpt_live_cfg = vapi_config.get_gpt_live_config(
        tenant_id, user_email, call_type="pre_call", s2s_config=s2s_config
    )
    # A client override replaces the assembled prompt wholesale, focus included —
    # the override IS the prompt, so nothing is smuggled into it.
    #
    # Both extras are offered, not imposed: only a provider that declares the
    # parameter is handed one (clienta today), so this shared voice config stays out
    # of every other tenant's business. See
    # libs/tenant_contract/prompt_capabilities.py.
    system_prompt = client_system_prompt or prompt_provider.get_assist_prompt(
        tam_user_id,
        tenant_id,
        summary_until_last_run,
        pre_selected_context=pre_selected_context,
        realtime_enabled=bool(realtime_cfg),
        s2s_enabled=bool(realtime_cfg) or bool(gpt_live_cfg),
    )

    # Scope transcriber keyterms to the rep's sleeve, same as post-call; without
    # it the keyterm list falls back to common terms only.
    sub_ta = resolve_sub_ta(tenant_id, tam_user_id)
    if vapi_config.use_custom_voice_for_assist(tenant_id):
        transcriber = vapi_config.get_transcriber(
            tenant_id,
            sub_ta,
            user_email=user_email,
            **optional_kwargs(
                vapi_config.get_transcriber, call_type="pre_call", s2s_config=s2s_config
            ),
        )
        voice = vapi_config.get_voice(tenant_id)
    else:
        transcriber = {
            "provider": "deepgram",
            "model": "nova-3",
            "language": "en",
            "keyterm": vapi_config.get_keyterm(tenant_id, sub_ta),
            "mipOptOut": True,
        }
        voice = {
            "provider": "11labs",
            "voiceId": vapi_config.get_voice_id(tenant_id),
            "stability": 0.8,
            "style": 0.0,
            "model": "eleven_multilingual_v2",
            "chunkPlan": vapi_config.get_chunk_plan(tenant_id),
            "fallbackPlan": {
                "voices": [
                    {
                        "provider": "vapi",
                        "voiceId": "Savannah",
                        "cachingEnabled": True,
                    }
                ]
            },
        }

    hipaa_enabled = is_hipaa_compliance_enabled(execution_type)
    logger.info(
        f"[compliancePlan] hipaaEnabled={hipaa_enabled} "
        f"execution_type={execution_type!r} session_id={session_id}"
    )

    agent = {
        "name": vapi_config.get_agent_name(tenant_id, "voice"),
        "transcriber": transcriber,
        "model": {
            "provider": "openai",
            "model": "gpt-5.2",
            "temperature": 0.1,
            "systemPrompt": system_prompt,
            "tools": vapi_tools.get_tools_for_persona(
                tenant_id,
                persona=persona,
                **optional_kwargs(
                    vapi_tools.get_tools_for_persona, tam_user_id=tam_user_id
                ),
            ),
        },
        "voice": voice,
        "firstMessageMode": "assistant-speaks-first-with-model-generated-message",
        "backgroundSpeechDenoisingPlan": {
            "smartDenoisingPlan": {"enabled": True},
        },
        "firstMessageInterruptionsEnabled": True,
        "modelOutputInMessagesEnabled": True,
        "silenceTimeoutSeconds": 180,
        "startSpeakingPlan": {
            "waitSeconds": 0.6,
            "smartEndpointingPlan": {
                "provider": "livekit",
            },
        },
        "maxDurationSeconds": 2400,
        "metadata": {
            "s2sEnabled": bool(realtime_cfg) or bool(gpt_live_cfg),
            "sessionId": session_id,
            "userId": user_id,
            "runId": run_id,
            "sessionType": "voice",
            "tamUserId": tam_user_id,
            "userEmail": user_email,
            "persona": persona,
            "summaryUntilLastRun": summary_until_last_run,
        },
        "compliancePlan": {"hipaaEnabled": hipaa_enabled},
        "server": {
            "url": f"https://{get_settings().voice.api_domain_name}/api/vapi/webhook",
            "timeoutSeconds": 20,
            "credentialId": get_settings().voice.webhook_credential_id,
        },
        "messagePlan": {
            "idleMessages": [
                "Are you still there?",
                "Can I help you with anything else?",
            ],
            # 60 -> 90. A long tool call is silent from the rep's side, and the
            # idle timer tracks THEIR speech, not ours — so at 60s the agent
            # interrupted its own work with "Are you still there?" while the
            # tool was still running. Measured on dev/qa: get_analysis at 60.5s,
            # 67.0s, 76.5s, and one qa question fired the nudge twice.
            # It also contradicts the tool's own delayed message ("Still working
            # on it…" at 10s), so the rep hears "I'm working" then "are you
            # there?" for the same call.
            #
            # 90 clears the observed tool durations. Note the ceiling: with
            # silenceTimeoutSeconds=180 and the customer.speech.timeout hook
            # also at 180, only ONE nudge now lands before hangup (90s), where
            # 60 allowed two (60s, 120s). That is the intended trade — fewer,
            # better-timed interruptions — not an oversight.
            "idleTimeoutSeconds": 90,
            "idleMessageMaxSpokenCount": 2,
            "idleMessageResetCountOnUserSpeechEnabled": True,
        },
        "hooks": [
            {
                "on": "customer.speech.timeout",
                "options": {"timeoutSeconds": 180},
                "do": [
                    {
                        "type": "say",
                        "exact": "I'll hang up the call now. Please start a new voice call if you need more help.",
                    },
                    {"type": "tool", "tool": {"type": "endCall"}},
                ],
            }
        ],
        "endCallMessage": "Goodbye! Have a nice one!",
    }
    if realtime_cfg:
        agent["realtime"] = realtime_cfg
    if gpt_live_cfg:
        agent["gptLive"] = gpt_live_cfg
    if gpt_live_cfg or realtime_cfg:
        # On either S2S pipeline the model, not our code, decides when to call
        # endCall, and a stuck hand-off leaves an explicit "end the call" unanswered
        # with nothing to time out (dev session a4a44a7e, 2026-10-11: three
        # requests, no delegation, no error). voice-vendor's end-call guard ends the
        # call if the model has not acted within a grace window. Pre-call only:
        # post-call runs a scripted close after an end request and must not be cut
        # short. Older vox builds ignore the key.
        agent["endCallGuard"] = {"enabled": True}
    return agent
