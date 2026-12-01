"""
Normalizes a rep's pre-picked HCP(s) out of ``pre_selected_context`` — the
payload TASelectionModal sends before a post-call voice session starts.

The frontend contract moved from a single ``hcp: {...}`` object to a
``hcps: [...]`` list (multi-HCP support, plus a freeform "Key Office
Contact" non-HCP name folded into the same list). Backward compatibility is
intentional: a stale cached frontend build may still send the old singular
``hcp`` shape during rollout, and both the client vapi tools and
`vapi_utils/post_call_agent_config.py` need the same normalization, hence a
shared helper rather than duplicating the fallback branch in both places.

Copied from ``libs/vapi_utils/pre_selected_context.py``, unchanged: the HCO
level parser it borrows from a client's account levels (the lazy import below)
is applied to every client's pick, as before (it moves with that pack in
phase 10).
"""

from typing import Any, Dict, List


def normalize_pre_selected_hcps(
    pre_selected_context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Return a flat list of ``{"hcp_name": str, "provider_user_id": Optional[str]}``
    entries, regardless of which shape the caller sent.

    Prefers the new ``hcps`` list; falls back to the old singular ``hcp``
    object only when ``hcps`` is absent/empty. Entries missing ``hcp_name``
    are dropped. Never raises — a malformed payload just yields ``[]``.
    """
    hcps = pre_selected_context.get("hcps")
    if isinstance(hcps, list) and hcps:
        return [h for h in hcps if h and h.get("hcp_name")]
    hcp = pre_selected_context.get("hcp")
    if hcp and hcp.get("hcp_name"):
        return [hcp]
    return []


def pre_selected_ids(pre_selected_context: Dict[str, Any]) -> Dict[str, Any] | None:
    """``{"hcps": [{"hcp_id", "hcp_name"}, ...], "hcp_ids": [...], "hco_id",
    "hco_name", "hco_level"}`` (each omitted if absent) — the rep's own directory pick,
    straight from ``pre_selected_context``, not dependent on any live/local
    lookup succeeding.

    Meant to be echoed through VAPI call metadata and read back post-call
    (see ``eoc_processor.py``) two ways: ``hcp_ids``/``hco_id`` as a
    ``known_hcp_ids``/``known_account_hco_id`` override applied AFTER
    extraction runs (a safety net), and the full ``hcps``/``hco_name`` pairs
    to synthesize a tool-result message SPLICED INTO extraction's input
    (same as a real eager-resolved entry) — so the LLM's own extraction,
    including nested ``discussions[].hcp_ids[].hcp_id``, sees the real id in
    tool-result text and populates it correctly itself, rather than needing
    every id-bearing field patched up after the fact.

    All of this exists because the eager live-lookup path
    (``resolve_pre_selected_context`` in the client vapi tools) only matches
    against the rep's LOCAL ``hcp_alignment`` feed table, so a real id
    picked via the live-CRM search (which deliberately finds accounts
    OUTSIDE that local feed) can fail to resolve there despite being
    genuinely valid — silently dropping the id from extraction even though
    the rep explicitly selected it. This snapshot lets the pick survive to
    extraction regardless of whether that local lookup succeeds. None when
    nothing has a real id (a purely freeform/typed pick has none to carry).

    ``hco_level`` is the picked account's OPAL level as a bare digit (e.g.
    ``"5"``), from ``hco.account_level_code`` — which the frontend copies off
    the live directory search row (``/v2/alignments/live``). It rides along so
    post-call extraction can store it next to ``hco_id`` (and PCFE's account
    entry gets a real level). Omitted when absent or unparseable."""
    hcps = [
        {"hcp_id": h["provider_user_id"], "hcp_name": h["hcp_name"]}
        for h in normalize_pre_selected_hcps(pre_selected_context)
        if h.get("provider_user_id")
    ]
    hco = pre_selected_context.get("hco") or {}
    hco_id = hco.get("provider_user_id")
    hco_name = hco.get("hco_name") if hco_id else None
    if not hcps and not hco_id:
        return None
    out: Dict[str, Any] = {}
    if hcps:
        out["hcps"] = hcps
        out["hcp_ids"] = [h["hcp_id"] for h in hcps]
    if hco_id:
        out["hco_id"] = hco_id
        if hco_name:
            out["hco_name"] = hco_name
        hco_level = _hco_level_digit(hco.get("account_level_code"))
        if hco_level:
            out["hco_level"] = hco_level
    return out


def _hco_level_digit(value: Any) -> str | None:
    """``"L5"`` / ``"L5–IDN"`` -> ``"5"``; None when unparseable.
    Never raises: a malformed level must not drop the rest of the pick."""
    if not value:
        return None
    try:
        from control_plane.features.call_logging.extension_points import CrmV2Pack
        from control_plane.tenancy import get_extensions

        level_digit = get_extensions().get(CrmV2Pack).account_levels().level_digit
        return level_digit(str(value))
    except Exception:
        return None


def join_names(names: List[str]) -> str:
    """'A' / 'A and B' / 'A, B, and C' — for filler/prompt text naming
    multiple pre-picked HCPs (including a freeform Key Office Contact,
    which travels in the same list)."""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])}, and {names[-1]}"
