"""
Post-call agent configuration only.

Copied from ``libs/vapi_utils/post_call_agent_config.py``. Changes:

- The prompt is the client pack's (``get_extensions().get(BasePromptProvider)``),
  given the visit inputs (CRM record, pick, eager lookups, s2s): the pack renders
  the visit briefing and any closing rule itself, byte for byte what this setup
  used to append (pinned per client against dev). A caller-supplied prompt gets
  the pack's ``post_call_appendix`` after it, as it got the briefing before.
  The briefing formatters, the sleeve checks and the per-tenant branches
  moved to the client packs.
- A client's s2s farewell on the endCall tool comes from its
  ``PostCallVoiceHooks`` (none registered: tools unchanged, as for every
  client without one before).
- The eager pick lookup now runs before the prompt (the prompt needs its
  result); it used to run alongside the prompt build.
- Settings instead of env reads (raw, old defaults).
"""

from typing import Optional

from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.features.voice.extension_points import (
    PostCallVoiceHooks,
    S2SCallConfig,
    VoiceAgentConfig,
    VoiceTools,
)
from control_plane.features.voice.services.hipaa import is_hipaa_compliance_enabled
from control_plane.features.voice.services.pre_selected_context import (
    pre_selected_ids,
)
from control_plane.prompts.provider import BasePromptProvider
from control_plane.tenancy import (
    client_extensions,
    client_user_directory,
    get_extensions,
)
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


def _resolve_persona_code(
    tenant_id: str,
    tam_user_id: Optional[str],
) -> Optional[str]:
    """Look up persona_code from the tenant's user seeder.

    Returns the persona_code (e.g. 'MSL', 'OS', 'FRM') or None.
    """
    if not tam_user_id:
        return None
    try:
        seeder = client_user_directory(tenant_id)
        if not seeder.user_exists(tenant_id, tam_user_id):
            return None
        data = seeder.get_user_data(tenant_id, tam_user_id) or {}
        return data.get("persona_code")
    except Exception as e:
        logger.warning(
            f"[post_call_agent_config] persona_code lookup failed "
            f"tenant_id={tenant_id} tam_user_id={tam_user_id} err={e}"
        )
        return None


def resolve_sub_ta(
    tenant_id: str,
    tam_user_id: Optional[str],
    selected_sub_ta: Optional[str] = None,
) -> Optional[str]:
    """Look up sub_ta from the tenant's user seeder for tool + keyterm scoping.

    If ``selected_sub_ta`` is provided (from the frontend dropdown), it is
    returned immediately without hitting the DB. Failures are swallowed and
    logged; we never want the tool-list scoping to break the post-call
    session. Returns None on any error, which preserves the pre-heme behavior
    (no tool filtering).
    """
    if selected_sub_ta:
        return selected_sub_ta
    if not tam_user_id:
        return None
    try:
        seeder = client_user_directory(tenant_id)
        if not seeder.user_exists(tenant_id, tam_user_id):
            return None
        data = seeder.get_user_data(tenant_id, tam_user_id) or {}
        sub_tas = data.get("sub_tas") or []
        return sub_tas[0] if sub_tas else None
    except Exception as e:
        logger.warning(
            f"[post_call_agent_config] sub_ta lookup failed "
            f"tenant_id={tenant_id} tam_user_id={tam_user_id} err={e}"
        )
        return None


async def _resolve_pre_selected_details(
    vapi_tools, tenant_id: str, tam_user_id: Optional[str], pre_selected_context: dict
) -> Optional[list]:
    """Best-effort call into the tenant's eager resolver (if it has one).
    None on any failure, or when the tenant doesn't implement eager
    resolution — both cases mean "fall back to the live-tool-call
    instruction", so a failure here must never raise. On success, returns a
    list of 1–2 ``{"tool_name", "tool_args", "context"}`` entries (see
    ``VapiToolsProvider.resolve_pre_selected_context``)."""
    if not tam_user_id:
        return None
    try:
        return await vapi_tools.resolve_pre_selected_context(
            tenant_id, tam_user_id, pre_selected_context
        )
    except Exception as e:
        logger.warning(
            f"[post_call_agent_config] eager pre_selected_context resolution "
            f"failed tenant_id={tenant_id} tam_user_id={tam_user_id} err={e}"
        )
        return None


async def get_post_call_agent_config(
    session_id,
    user_id,
    tam_user_id,
    run_id,
    tenant_id: str,
    user_email: Optional[str] = None,
    persona: Optional[str] = None,
    client_system_prompt: Optional[str] = None,
    user_role: Optional[str] = None,
    selected_sub_ta: Optional[str] = None,
    crm_call_context: Optional[dict] = None,
    pre_selected_context: Optional[dict] = None,
    execution_type: Optional[str] = None,
):
    """Build post-call assistant config."""
    prompt_provider = _prompt_provider(tenant_id)
    vapi_config = client_extensions(tenant_id).get(VoiceAgentConfig)
    vapi_tools = client_extensions(tenant_id).get(VoiceTools)
    # Resolved before the prompt: either S2S pipeline means the prompt needs the
    # respelling block (no TTS text stage for chunkPlan replacements to reach).
    s2s_config = S2SCallConfig.resolve(tenant_id, user_email, "post_call")
    realtime_cfg = vapi_config.get_realtime_config(
        tenant_id, user_email, call_type="post_call", s2s_config=s2s_config
    )
    gpt_live_cfg = vapi_config.get_gpt_live_config(
        tenant_id, user_email, call_type="post_call", s2s_config=s2s_config
    )
    s2s_enabled = bool(realtime_cfg) or bool(gpt_live_cfg)

    # A scheduled call's own who/where/when (crm_call_context) is the
    # higher-fidelity source when both are present, so pre_selected_context
    # is only worth eagerly resolving when it'll actually be used below.
    should_resolve_pre_selected = bool(pre_selected_context) and not crm_call_context
    eager_resolutions = (
        await _resolve_pre_selected_details(
            vapi_tools, tenant_id, tam_user_id, pre_selected_context
        )
        if should_resolve_pre_selected
        else None
    )

    # Snapshot the rep's own pick as plain ids, independent of whether the
    # eager live-lookup above found it in the rep's local hcp_alignment feed
    # — see pre_selected_ids's docstring for why that lookup can miss a
    # genuinely valid id (one found via the live-CRM search, which reaches
    # beyond the local feed on purpose). Echoed through call metadata so
    # eoc_processor.py can use it as a known-id override for post-call
    # extraction even when eager_resolutions came back empty.
    known_pre_selected_ids = (
        pre_selected_ids(pre_selected_context) if pre_selected_context else None
    )
    if crm_call_context:
        # The scheduled call's briefing wins; the pick is not used.
        pre_selected_context = None
        eager_resolutions = None
        known_pre_selected_ids = None

    sub_ta = resolve_sub_ta(tenant_id, tam_user_id, selected_sub_ta=selected_sub_ta)
    persona_code = _resolve_persona_code(tenant_id, tam_user_id)
    effective_persona = persona_code or user_role

    # The client's prompt carries the visit briefing (and its closing rule)
    # itself; a caller-supplied prompt gets the same appendix after it.
    visit = dict(
        s2s_enabled=s2s_enabled,
        crm_call_context=crm_call_context,
        pre_selected_context=pre_selected_context,
        eager_resolutions=eager_resolutions,
        # A real directory pick (known_pre_selected_ids) is trusted like an
        # eager lookup that found it: the briefing says no lookup is needed.
        pick_resolved=bool(eager_resolutions or known_pre_selected_ids),
    )
    if client_system_prompt:
        system_prompt: str = (
            client_system_prompt
            + prompt_provider.get_post_call_appendix(
                tam_user_id,
                tenant_id,
                user_role=user_role,
                selected_sub_ta=selected_sub_ta,
                **visit,
            )
        )
        prompt_variant: Optional[str] = None
    else:
        result = await prompt_provider.get_post_call_prompt(
            tam_user_id,
            tenant_id,
            user_role=user_role,
            selected_sub_ta=selected_sub_ta,
            **visit,
        )
        # Providers may return either a plain prompt string (legacy) or a
        # ``(prompt, variant)`` tuple.  Unpack defensively to support both.
        if isinstance(result, tuple):
            system_prompt, prompt_variant = result
        else:
            system_prompt, prompt_variant = result, None

    tools = vapi_tools.get_post_call_tools(
        tenant_id,
        sub_ta=sub_ta,
        user_role=effective_persona,
        # Only personalize the lookup tools' filler when a LIVE call to them
        # is actually expected (the briefing asks for the lookup). When
        # eager_resolutions already succeeded OR the rep's pick carries a real
        # id (known_pre_selected_ids — trusted the same way for prompt
        # purposes), the prompt tells the model not to call these tools for
        # the pre-selected pick at all — if it calls one anyway (another
        # attendee, a correction, or non-compliance), that's necessarily NOT
        # about the pre-selected person, so the filler must fall back to the
        # generic wording rather than confidently naming the wrong person.
        pre_selected_context=(
            None
            if (eager_resolutions or known_pre_selected_ids)
            else pre_selected_context
        ),
    )
    hooks = _client_extensions(tenant_id).get(PostCallVoiceHooks, None)
    sign_off = hooks.s2s_end_call_sign_off() if hooks is not None else None
    if sign_off is not None and s2s_enabled:
        # The voice worker's endCall speaks and awaits its own farewell.
        # Speaking the prompt's sign-off first produces two closing responses.
        tools = [
            {**tool, "farewellMessage": sign_off}
            if tool.get("type") == "endCall"
            else tool
            for tool in tools
        ]
    hipaa_enabled = is_hipaa_compliance_enabled(execution_type)
    logger.info(
        f"[compliancePlan] hipaaEnabled={hipaa_enabled} "
        f"execution_type={execution_type!r} session_id={session_id}"
    )
    agent = {
        "name": vapi_config.get_agent_name(tenant_id, "post_call"),
        "transcriber": vapi_config.get_transcriber(
            tenant_id,
            sub_ta,
            user_email=user_email,
            **optional_kwargs(
                vapi_config.get_transcriber,
                call_type="post_call",
                s2s_config=s2s_config,
                # Multi-TA personas (KAM / OCE / PMAM / FRM) log every TA they
                # cover in one call, so bias the transcriber on all of them.
                persona_code=persona_code,
            ),
        ),
        "model": vapi_config.get_model_config(tenant_id, system_prompt, tools),
        "voice": vapi_config.get_voice(tenant_id),
        "firstMessageMode": "assistant-speaks-first-with-model-generated-message",
        "backgroundSpeechDenoisingPlan": {
            "smartDenoisingPlan": {"enabled": True},
        },
        "firstMessageInterruptionsEnabled": True,
        "modelOutputInMessagesEnabled": True,
        "silenceTimeoutSeconds": 70,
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
            "userEmail": user_email,
            "userId": user_id,
            "runId": run_id,
            "sessionType": "post_call",
            "tamUserId": tam_user_id,
            "persona": persona,
            # Persisted on the session row so the compliance dashboard can
            # split sessions into "Open-Ended Prompt" vs "Standard prompt"
            # cohorts. Null for tenants that don't return a variant.
            "promptVariant": prompt_variant,
            # VAPI echoes this metadata back verbatim in the end-of-call
            # webhook (same channel promptVariant already round-trips
            # through). eoc_processor uses it to synthesize a tool-call/
            # tool-result message pair for post-call extraction — which only
            # trusts an hcp/site id found in a REAL tool-result message —
            # since skipping the live tool call here means there'd otherwise
            # be nothing in the transcript for that guardrail to verify
            # against. Null when nothing was eagerly resolved.
            "eagerToolResolution": eager_resolutions,
            # The rep's raw pick, ids only — see known_pre_selected_ids above
            # for why this exists alongside (not instead of) eagerToolResolution.
            # Null when nothing was pre-selected or nothing had a real id.
            "preSelectedIds": known_pre_selected_ids,
        },
        "compliancePlan": {"hipaaEnabled": hipaa_enabled},
        "server": {
            "url": f"https://{get_settings().voice.api_domain_name}/api/vapi/webhook",
            "timeoutSeconds": 20,
            "credentialId": get_settings().voice.webhook_credential_id,
        },
        "messagePlan": vapi_config.get_post_call_message_plan(),
        "hooks": [
            {
                "on": "customer.speech.timeout",
                "options": {"timeoutSeconds": 60},
                "do": [
                    {
                        "type": "say",
                        "exact": "I'll hang up the call now. Please start a new post call to log the call.",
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
    return agent
