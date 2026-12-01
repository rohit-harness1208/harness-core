"""
End-of-call report orchestrator.
Coordinates transcript extraction, transformation, summary generation, and persistence.

Copied from ``processors/vapi_processors/eoc_processor.py``. Changes:

- The tenant is the deployment's data tenant (``tenant_key()``) instead of a
  raw ``TENANT_NAME`` read; pack lookups by it pick the deployment's own pack
  (``tenancy.client_extensions``).
- The run is saved through ``Conversations`` (same record, same SQL), and the
  session extract runs through this feature's ``session_extract`` service.
- The transcript helpers and the eager-resolution messages are this feature's
  copies.
- The session title and the summaries are still the client's workflow provider
  from the old client registry (``_workflow_provider``); it goes with the
  registry in phase 10.
- The unused ``generate_and_save_session_title`` import (kept only for old
  tests to patch) is not copied.
"""

from typing import Dict, Optional

from libs.logging.logging import get_logger
from libs.sentry import add_breadcrumb, capture_exception

from control_plane.features.conversations import Conversations, SessionWorkflow
from control_plane.features.voice.domain.eager_tool_resolution import (
    build_eager_tool_resolution_messages as _build_eager_tool_resolution_messages,
)
from control_plane.features.voice.services.session_extract import (
    run_and_store as _run_session_extract,
)
from control_plane.features.voice.services.session_extract import (
    session_date_from_epoch_ms,
)
from control_plane.features.voice.services.transcript import (
    build_plaintext_transcript,
    extract_prerequisites,
    transform_transcript_messages,
)
from control_plane.tenancy import client_extensions, tenant_key

logger = get_logger(__name__)


def _workflow_provider(tenant_id):
    """The client's workflow provider (old registry; seam for tests)."""
    return client_extensions(tenant_id).get(SessionWorkflow)


async def save_voice_call_run(*args, **kwargs) -> None:
    await Conversations().save_voice_call_run(*args, **kwargs)


def _synthesize_pre_selected_resolutions(
    pre_selected_ids: Dict, already_resolved_tools: set
) -> list:
    """Build resolution-shaped entries (same ``{"tool_name", "tool_args",
    "context"}`` shape a real eager resolution produces) straight from the
    rep's raw pre-selected pick, for whichever of HCP/HCO the real eager
    lookup DIDN'T already cover (``already_resolved_tools``) — skips one
    already covered rather than duplicating it.

    Spliced into ``extraction_messages`` exactly like a real eager
    resolution (see the call site below) so the LLM's OWN extraction sees
    the real id in tool-result text and populates it correctly itself,
    including nested ``discussions[].hcp_ids[].hcp_id`` — which a
    post-extraction ``known_hcp_ids`` override alone can't reach, since that
    only patches the top-level ``hcps[]`` list. This is the same
    local-hcp_alignment-feed gap documented on ``pre_selected_ids`` in
    ``libs/vapi_utils/pre_selected_context.py`` — confirmed live: a rep who
    picked 3 HCPs this way got a session_extract with those names correctly
    captured by the LLM but every ``discussions[].hcp_ids[].hcp_id`` null,
    since nothing had ever put those real ids into tool-result text for the
    guardrail to trust."""
    resolutions = []
    hcps = pre_selected_ids.get("hcps") or []
    if hcps and "get_hcp_info_post_call" not in already_resolved_tools:
        context = "\n".join(
            f"<hcp_info_{h['hcp_id']}>\nhcp_name: {h['hcp_name']}\n"
            f"</hcp_info_{h['hcp_id']}>"
            for h in hcps
        )
        resolutions.append(
            {
                "tool_name": "get_hcp_info_post_call",
                "tool_args": {
                    "clienta_ids": [h["hcp_id"] for h in hcps],
                    "hcp_names": None,
                },
                "context": context,
            }
        )
    hco_id = pre_selected_ids.get("hco_id")
    if hco_id and "get_site_info_post_call" not in already_resolved_tools:
        hco_name = pre_selected_ids.get("hco_name") or hco_id
        resolutions.append(
            {
                "tool_name": "get_site_info_post_call",
                "tool_args": {"site_id": hco_id},
                # The id itself must appear in this text too (not just the
                # name) — the from_tool guardrail (_null_unverified) trusts
                # an id ONLY if it finds that exact string somewhere in a
                # tool-result message; a context with just the name would
                # silently leave account.hco_id null again.
                "context": (
                    f"<site_info>\nsite_of_care_id: {hco_id}\n"
                    f"site_of_care_name: {hco_name}\n</site_info>"
                ),
            }
        )
    return resolutions


def _known_account_hco_level(
    known_account_hco_id: Optional[str], pre_selected_ids: Dict
) -> Optional[str]:
    """The picked account's level (bare digit, e.g. ``"5"``) to store next to
    ``known_account_hco_id`` — ONLY when that id is the rep's own directory pick
    (``pre_selected_ids.hco_id``, whether the eager lookup confirmed it or not).
    The level was read off that exact account's search row, so pairing it with
    any other id (or with an id the LLM chose) would mislabel the account."""
    if not known_account_hco_id:
        return None
    picked_id = pre_selected_ids.get("hco_id")
    if not picked_id or str(picked_id) != str(known_account_hco_id):
        return None
    return pre_selected_ids.get("hco_level") or None


# Shown to the rep as the run's transcript/summary source when a call ended
# before any real turn happened (see _persist_empty_run) — a single
# synthetic AI-type message rather than an empty list, so the Call Summary
# screen has something legible to display instead of blank/placeholder text.
_NO_CONVERSATION_MESSAGE_TEXT = "Call terminated before any conversation took place."


def _no_conversation_message() -> Dict:
    return {"type": "ai", "data": {"content": _NO_CONVERSATION_MESSAGE_TEXT}}


async def _persist_empty_run(prerequisites: Dict, call_id: str) -> None:
    """Save a Run for a call that ended with no transcript/no messages after
    filtering — see the two call sites in process_end_of_call_report for why
    this must still happen rather than returning with nothing saved. Carries
    one synthetic "call terminated" message rather than an empty list (see
    _no_conversation_message), so the rep-facing Call Summary shows a clear
    note instead of the generic "Voice call conversation run" fallback."""
    messages = [_no_conversation_message()]
    await save_voice_call_run(
        prerequisites["session_id"],
        call_id,
        prerequisites["run_id"],
        messages,
        user_id=prerequisites["user_id"],
        voice_session_start_time=prerequisites["voice_session_start_time"],
        session_type=prerequisites["session_type"],
        session_duration=prerequisites["duration_seconds"],
        plaintext_transcript=build_plaintext_transcript(messages),
    )


async def process_end_of_call_report(webhook_data: Dict, call_id: str) -> None:
    """
    Process an end-of-call report through four sequential stages:
      1. Extract prerequisites (session/run metadata, transcript) from the webhook.
      2. Transform the VAPI transcript into our internal message format.
      3. Generate and save session title + tenant-specific conversation summary.
      4. Persist the run and trigger voice session summary (if applicable).
    """
    logger.info(f"Starting processing of end-of-call report for call {call_id}")

    add_breadcrumb(
        message=f"Started processing end-of-call report for call {call_id}",
        category="webhook_processing",
        level="info",
        data={"call_id": call_id},
    )

    try:
        tenant_id = tenant_key()

        # Stage 1: Extract prerequisites
        prerequisites = extract_prerequisites(webhook_data, call_id)

        if not prerequisites["transcript"]:
            logger.debug("No messages found in end-of-call report")
            # Still persist an empty run: the frontend's post-call spinner
            # polls until this session has at least one Run row
            # (hasConversationEvents) — returning here with nothing saved
            # left a call started-and-ended-instantly with no way to ever
            # satisfy that poll, so it ran to the 15-minute timeout instead
            # of resolving immediately. No title/summary to generate (no
            # content), so those stages are still correctly skipped.
            await _persist_empty_run(prerequisites, call_id)
            return

        # Stage 2: Transform transcript → internal message format
        messages = transform_transcript_messages(
            prerequisites["transcript"],
            call_id,
            prerequisites["run_id"],
            tenant_id=tenant_id,
            s2s_enabled=prerequisites.get("s2s_enabled", False),
        )

        if not messages:
            logger.debug("No user/bot messages found after filtering")
            await _persist_empty_run(prerequisites, call_id)
            return

        # Build plain-text transcript in "AI: / User:" format from transformed messages
        plaintext_transcript = build_plaintext_transcript(messages)

        # Stage 3: Generate and save session title + conversation summary (tenant-specific)
        workflow = _workflow_provider(tenant_id)
        await workflow.generate_and_save_session_title(
            prerequisites["session_id"],
            messages,
            tam_user_id=prerequisites["tam_user_id"],
        )
        # If get_post_call_agent_config eagerly resolved the rep's pre-picked
        # HCP(s)/HCO (skipping the live tool call as a latency optimization),
        # thread it through so the summary LLM's own tool-result block isn't
        # empty — without it, ConversationSummary.hcps[].clienta_id/site_of_care_id
        # (and everything downstream that reads them, e.g.
        # post_call_feature_extractions.hcp_details) come back null even
        # though the lookup really did happen, just eagerly rather than live.
        # A list of 0-2 entries — hcp(s) and/or hco resolve independently.
        # Normalize the old singular-dict shape too: VAPI echoes back
        # whatever metadata was embedded at call start, so a session that
        # started before this shape changed but ends after still arrives
        # here as a single dict — iterating that as a list yields its keys
        # (plain strings), not resolution dicts.
        eager_tool_resolutions = prerequisites.get("eager_tool_resolution")
        if isinstance(eager_tool_resolutions, dict):
            eager_tool_resolutions = [eager_tool_resolutions]
        summary_result = await workflow.generate_and_save_conversation_summary(
            prerequisites["session_id"],
            messages,
            prerequisites["session_type"],
            prerequisites["tam_user_id"],
            prerequisites["user_id"],
            tenant_id=tenant_id,
            raw_transcript=plaintext_transcript,
            persona=prerequisites.get("persona"),
            prompt_variant=prerequisites.get("prompt_variant"),
            eager_tool_resolution=eager_tool_resolutions,
        )
        redacted_transcript, feature_ctx = (
            summary_result if summary_result else (None, None)
        )

        # Stage 4a: Persist run — use redacted transcript if available
        if redacted_transcript:
            messages = redacted_transcript

        await save_voice_call_run(
            prerequisites["session_id"],
            call_id,
            prerequisites["run_id"],
            messages,
            user_id=prerequisites["user_id"],
            voice_session_start_time=prerequisites["voice_session_start_time"],
            session_type=prerequisites["session_type"],
            session_duration=prerequisites["duration_seconds"],
            plaintext_transcript=plaintext_transcript,
        )

        # Config-driven session extract → session_extracts, at the FIRST PASS (right
        # after the run is saved), using the run's messages (transcript + tool calls,
        # so ids come from the tool results). Best-effort — never breaks the pipeline.
        # If get_post_call_agent_config eagerly resolved the rep's pre-picked
        # HCP(s)/HCO (skipping the live tool call as a latency optimization),
        # splice in a synthetic tool-call/tool-result pair PER resolved entry
        # for extraction's eyes only — the real, persisted run
        # (save_voice_call_run above) already ran and is untouched.
        logger.info(
            f"[eoc] session_id={prerequisites['session_id']} "
            f"eager_tool_resolution={eager_tool_resolutions!r}"
        )
        extraction_messages = messages
        # When the picked HCO was resolved by a real directory id
        # (resolve_site_by_id — see clienta/vapi/tools.py), we already know the
        # account with certainty. Force-seeding it below bypasses a genuine
        # ambiguity in the summary LLM's own inference: its schema
        # instruction says "never infer an account from an HCP's own site
        # alone", and when the picked account happens to BE one of the
        # picked HCPs' own registered site, the LLM can inconsistently
        # decide that a real, distinct get_site_info_post_call tool result
        # still counts as "just the HCP's site" and decline to set it —
        # even though the rep explicitly picked this account themselves.
        # Mirrors known_account_hco_id above, for HCP(s): when the rep
        # pre-picked an HCP by a real directory id (resolve_pre_selected_context
        # -> _resolve_hcps_eagerly), the pick is never re-asked/re-confirmed
        # live (see post_call_common.py's step_1_tool_call skip), so the
        # transcript itself may carry no spoken statement of who the rep met
        # — leaving it to chance whether the summary LLM's own "each distinct
        # HCP the rep met with" extraction decides to include them. Force-
        # guaranteeing these known, rep-confirmed ids removes that guesswork;
        # only ids (never the fuzzy-matched freeform-name path) are known
        # with the same certainty as a real directory pick.
        known_account_hco_id = None
        known_hcp_ids = None
        if eager_tool_resolutions:
            for resolution in eager_tool_resolutions:
                extraction_messages = (
                    extraction_messages
                    + _build_eager_tool_resolution_messages(
                        resolution, prerequisites["run_id"]
                    )
                )
                if resolution.get("tool_name") == "get_site_info_post_call":
                    known_account_hco_id = resolution.get("tool_args", {}).get(
                        "site_id"
                    )
                if resolution.get("tool_name") == "get_hcp_info_post_call":
                    known_hcp_ids = resolution.get("tool_args", {}).get("clienta_ids")

        # Fallback to the rep's raw pre-selected ids (recorded at call start —
        # see pre_selected_ids in libs/vapi_utils/pre_selected_context.py)
        # when the eager live lookup above didn't yield them. That lookup
        # only matches against the rep's LOCAL hcp_alignment feed table, so a
        # real id picked via the live-CRM search (which deliberately finds
        # accounts OUTSIDE that local feed) can miss there despite being
        # genuinely valid — confirmed live: a rep-picked HCP/HCO found via
        # live search was silently dropped from extraction (hcp_id/hco_id
        # both null) even though the rep explicitly selected it. The raw pick
        # is trusted directly here rather than re-verified, same as an
        # eager-resolved id already is above.
        pre_selected_ids = prerequisites.get("pre_selected_ids") or {}
        if known_account_hco_id is None:
            known_account_hco_id = pre_selected_ids.get("hco_id")
        if known_hcp_ids is None:
            known_hcp_ids = pre_selected_ids.get("hcp_ids")
        known_account_hco_level = _known_account_hco_level(
            known_account_hco_id, pre_selected_ids
        )

        # Splice a SYNTHESIZED resolution (same shape/handling as a real
        # eager one above) for whichever of HCP/HCO the real eager lookup
        # didn't cover, straight from the rep's raw pick — so the LLM's own
        # extraction sees the real id in tool-result text and populates it
        # correctly ITSELF, including nested discussions[].hcp_ids[].hcp_id,
        # which known_hcp_ids/known_account_hco_id above can't reach (those
        # only patch the top-level hcps[]/account.hco_id after the fact).
        # Confirmed live: without this, hcps[] ended up with duplicate
        # entries (one name-only from the LLM, one id-only appended by
        # known_hcp_ids) instead of one merged name+id entry per HCP, and
        # every discussions[].hcp_ids[].hcp_id stayed null.
        already_resolved_tools = {
            r.get("tool_name") for r in eager_tool_resolutions or []
        }
        for resolution in _synthesize_pre_selected_resolutions(
            pre_selected_ids, already_resolved_tools
        ):
            extraction_messages = (
                extraction_messages
                + _build_eager_tool_resolution_messages(
                    resolution, prerequisites["run_id"]
                )
            )

        await _run_session_extract(
            prerequisites["session_id"],
            tenant_id,
            extraction_messages,
            user_id=prerequisites["user_id"],
            provider_user_id=prerequisites["tam_user_id"],
            known_account_hco_id=known_account_hco_id,
            known_account_hco_level=known_account_hco_level,
            known_hcp_ids=known_hcp_ids,
            persona=prerequisites.get("persona"),
            session_date=session_date_from_epoch_ms(
                prerequisites.get("voice_session_start_time")
            ),
        )

        # Stage 4b: Feature extraction — disabled; now triggered via PATCH /session/{id}/conversation-summary
        # await workflow.run_post_save_feature_extraction(
        #     prerequisites["session_id"], prerequisites["run_id"], feature_ctx
        # )

        # Stage 4c: Generate voice session summary (tenant-specific, fire-and-forget)
        if prerequisites["session_type"] == "voice":
            workflow.generate_and_save_session_conversation_summary(
                prerequisites["session_id"], prerequisites["run_id"]
            )

        logger.info(f"Successfully processed end-of-call report for call {call_id}")

    except Exception as e:
        logger.error(f"Failed to process end-of-call report: {e}")
        capture_exception(
            e,
            tags={
                "component": "eoc_processor",
                "function": "process_end_of_call_report",
                "call_id": call_id,
                "error_type": "end_of_call_processing",
            },
            extra={
                "error_message": str(e),
                "call_id": call_id,
                "webhook_data_keys": list(webhook_data.keys()) if webhook_data else [],
            },
        )
        raise
