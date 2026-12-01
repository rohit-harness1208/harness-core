"""Reasoning-summary streaming configuration for the chat agents.

OpenAI never exposes raw reasoning tokens — only *summaries*, requested via
the Responses API ``reasoning`` parameter. Those summaries are the sole
source of the frontend's live "thinking" timeline: the model emits summary
deltas, ``agent.streaming.StreamFormatter`` turns them into ``reasoning_delta``
stream events, and the FE accumulates them into ``streamingSteps``.

``effort`` is what decides whether a summary exists at all, and the failure
mode is silent. At ``effort: "low"`` the model often does too little
reasoning to summarise: it still *opens* a reasoning block, so the stream
carries a lone ``reasoning_start`` with no ``reasoning_delta`` behind it —
and the FE deliberately ignores ``reasoning_start``. Nothing renders, and
nothing errors.

Measured against ``gpt-5.2``, 12 runs across 3 prompts:

===================  ==========================  ==============
config               runs with reasoning         avg turn time
===================  ==========================  ==============
``low`` / auto       8/12 (0/4 on one prompt)    11.2s
``low`` / detailed   7/12 (0/4 on one prompt)    ~11s
``medium`` / auto    12/12                       16.7s
===================  ==========================  ==============

Two things that look like fixes and are not:

- ``summary: "detailed"`` changes nothing. It controls how verbose a summary
  is once one exists, not whether the model reasons enough to produce one.
- Retrying. The blanks are not random — they track prompt complexity. One
  simple prompt produced zero reasoning on 4 of 4 runs at ``low`` and 4 of 4
  runs *with* reasoning at ``medium``.

Chat therefore stays at ``low`` by deliberate choice: latency is the higher
priority and ``medium`` costs ~49% more turn time. Raising it is a one-line
change here if that trade is ever revisited.

Keyed by session ``source`` so a new surface can opt into a different
profile without another inline ternary in an agent constructor.

Copied from ``libs/workflow/reasoning_config.py``. Changes: the Polaris HQ
profile is gone (Polaris is removed; a ``polaris_hq`` request gets 410 before an
agent is built), and ``ENVIRONMENT`` comes from Settings
(``deployment.environment``, required and stripped, then lowered as before).

Summaries are only requested in dev/qa/local. Everywhere else — prod, and
an unset or unexpected ``ENVIRONMENT`` (fail closed) — the ``summary`` key
is dropped, so the model returns no reasoning text: nothing is streamed as
``reasoning_delta``, persisted to history, or rebuilt by the FE on reload.
``effort`` is kept, so the model reasons exactly as much as before. The
empty reasoning block it still opens surfaces only as ``reasoning_start``,
which the FE ignores.
"""

from typing import Optional

from control_plane.config import get_settings

# Interactive chat (ClientA and every other tenant). Deliberately left at ``low``:
# latency is the higher priority, and ``medium`` costs ~49% more turn time.
# The accepted trade is a blank timeline on low-complexity turns.
CHAT_REASONING = {"effort": "low", "summary": "auto"}

# Environments allowed to receive reasoning summaries. An allow-list rather
# than ``!= "prod"`` so a prod cell with a missing or unexpected ENVIRONMENT
# never leaks reasoning text.
_SUMMARY_ENVIRONMENTS = frozenset({"dev", "qa", "local"})

# Per-source profiles. Empty since Polaris HQ (the only entry) was removed.
_BY_SOURCE: dict[str, dict] = {}


def reasoning_for_turn(
    source: Optional[str], session_type: Optional[str] = None
) -> dict:
    """The reasoning config of a turn. A voice call's delegated turn uses the client's
    ``voice_reasoning`` effort when its ``config.yaml`` sets one (nobody reads a reasoning
    timeline on a call, and every second of thinking is silence); every other turn, and a
    client that sets none, follows its ``source`` (see ``reasoning_for_source``)."""
    if session_type == "voice":
        effort = _voice_effort()
        if effort:
            return {"effort": effort}
    return reasoning_for_source(source)


def _voice_effort() -> Optional[str]:
    try:
        from control_plane.tenancy import get_tenant_context

        return get_tenant_context().config.voice_reasoning
    except Exception:  # no client known (unit tests): the source's profile applies
        return None


def reasoning_for_source(source: Optional[str]) -> dict:
    """Return the reasoning config for a session ``source``.

    Unknown, empty, and ``None`` sources fall back to the chat profile.
    Outside dev/qa/local the ``summary`` key is dropped (see module docstring).

    Always returns a fresh dict: callers pass this straight to ``ChatOpenAI``
    and some stash it on ``self``, so handing out the module-level constant
    would let one agent's mutation leak into the next one built in the same
    process.
    """
    profile = _BY_SOURCE.get(source or "", CHAT_REASONING)
    if _summaries_enabled():
        return dict(profile)
    return {key: value for key, value in profile.items() if key != "summary"}


def _summaries_enabled() -> bool:
    """True when this deployment may stream reasoning summaries to users.

    Read per call, not at import, so it always reflects the running env.
    """
    environment = (get_settings().deployment.environment or "").strip().lower()
    return environment in _SUMMARY_ENVIRONMENTS
