"""
Opt-in prompt-provider capabilities.

``pre_selected_context`` — the HCP/account a rep opened a pre-call session from
(a directory flashcard) — is one client's feature. Only that client's prompt provider declares
the parameter.

The two places that build prompts (``libs/workflow/agent.py`` for chat and
``libs/vapi_utils/assist_agent_config.py`` for voice) are tenant-agnostic: they
resolve a provider from the registry and call it. Widening the ``PromptProvider``
ABC to carry this parameter would have dragged every tenant into one client's change —
every implementation would need updating, and reviewers of an unrelated tenant
would have to reason about a feature that tenant does not have.

So instead the callers **ask**: does this provider's method take a
``pre_selected_context``? Pass it only if so.

A tenant opts in by adding the parameter to its ``get_system_prompt`` /
``get_assist_prompt`` signature — nothing else. Until it does:

* it is never handed one, so its rendered prompts stay byte-identical, and
* a payload that arrives for it anyway is **inert rather than a TypeError**. That
  matters because the frontend is shared: the flashcard prep footer is gated on
  ``precallAvailable``, not on tenant, so another tenant's rep can legitimately
  send one.

``optional_kwargs`` is the same idea with the parameter name lifted out, for the
opt-ins that came after: ``session_id`` (``libs/workflow/agent.py``) and
``realtime_enabled`` (``libs/vapi_utils/assist_agent_config.py``).

Copied from ``libs/tenant_contract/prompt_capabilities.py`` as a client-pack
extension point (socket): it is core's helper for asking a client method which
optional arguments it declares, not a client lookup. Changes: none.
"""

import inspect
from typing import Any, Callable, Dict, Optional

_PARAM = "pre_selected_context"


def _accepts_pre_selected_context(method: Callable[..., Any]) -> bool:
    """Whether ``method`` declares ``pre_selected_context`` (or a ``**kwargs`` sink).

    Never raises: a builtin or C-implemented callable has no introspectable
    signature, and an un-introspectable provider is treated as not supporting the
    parameter — the safe direction, since the alternative is a TypeError on a live
    chat turn.
    """
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    if _PARAM in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def optional_kwargs(method: Callable[..., Any], **candidates: Any) -> Dict[str, Any]:
    """Only those ``candidates`` that ``method`` actually declares.

    Same contract as ``pre_selected_context_kwargs`` generalised to any parameter:
    a tenant that has not opted in keeps a byte-identical call, and an
    un-introspectable callable receives nothing rather than a TypeError mid-turn.
    """
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def pre_selected_context_kwargs(
    method: Callable[..., Any],
    pre_selected_context: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """``{"pre_selected_context": ...}`` when there is one and ``method`` takes it.

    ``{}`` otherwise — so the resulting call is byte-identical to the pre-feature
    one for every tenant that has not opted in, and for every turn that has no
    focus (the overwhelming majority).

    Usage::

        provider.get_system_prompt(
            rep, tenant, source=source,
            **pre_selected_context_kwargs(provider.get_system_prompt, focus),
        )
    """
    if pre_selected_context is None:
        return {}
    if not _accepts_pre_selected_context(method):
        return {}
    return {_PARAM: pre_selected_context}
