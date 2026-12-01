"""Tenant-agnostic helpers for reading and editing HCP / account names on the
``sessions.hcps`` JSONB array.

These functions only ever read/write the ``hcp_name`` / ``account_name`` fields
(with camelCase fallbacks for migrated rows) that live on each ``hcps`` item.
The *resolution* of those names (looking them up against ``hcp_alignment``) is
tenant-specific and stays in the client's provider; this module is purely mechanical
so it can back both the GET response and the summary PATCH.

Copied from ``session/services/hcp_name_utils.py`` (unchanged).
"""

from typing import Any, List, Optional, Tuple

# Field keys on each hcps item. snake_case is what the ClientA enrichment writes
# today; the camelCase alternates cover migrated / legacy rows.
_HCP_KEYS = ("hcp_name", "hcpName")
_ACCOUNT_KEYS = ("account_name", "accountName")


def _dedupe_names(hcps: Any, keys: Tuple[str, ...]) -> List[str]:
    """Return non-empty names for ``keys``, deduped, first-seen order preserved."""
    if not isinstance(hcps, list):
        return []
    seen: set[str] = set()
    names: List[str] = []
    for item in hcps:
        if not isinstance(item, dict):
            continue
        name = next((item.get(k) for k in keys if item.get(k)), None)
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def hcp_names_from_hcps(hcps: Any) -> List[str]:
    """Deduped HCP names from the hcps JSONB array (first-seen order)."""
    return _dedupe_names(hcps, _HCP_KEYS)


def account_names_from_hcps(hcps: Any) -> List[str]:
    """Deduped account/site names from the hcps JSONB array (first-seen order)."""
    return _dedupe_names(hcps, _ACCOUNT_KEYS)


def _apply_one(
    hcps: List[dict], new_names: List[str], keys: Tuple[str, ...]
) -> Optional[str]:
    """Positionally map derived names -> new names and rewrite matching items.

    Returns a warning string when the incoming array length does not match the
    derived list (in which case nothing is changed for this array), else None.
    """
    current = _dedupe_names(hcps, keys)
    if len(new_names) != len(current):
        return (
            f"incoming names length {len(new_names)} does not match derived "
            f"length {len(current)}; skipping"
        )
    mapping = {old: new for old, new in zip(current, new_names)}
    for item in hcps:
        if not isinstance(item, dict):
            continue
        for key in keys:
            old = item.get(key)
            if old and old in mapping:
                item[key] = mapping[old]
                break
    return None


def apply_name_edits(
    hcps: Any,
    hcp_names: Optional[List[str]] = None,
    account_names: Optional[List[str]] = None,
) -> Tuple[Any, List[str]]:
    """Apply edited HCP / account names to a copy of the hcps array.

    Names are matched positionally against the deduped derived lists (same logic
    as the GET) and every item carrying an old name is updated to the new name.
    On a length mismatch that array is skipped and a warning is returned; the
    other array is still applied. Returns ``(updated_hcps, warnings)``.
    """
    warnings: List[str] = []
    if not isinstance(hcps, list):
        return hcps, ["hcps is not a list; skipping name edits"]

    updated = [dict(item) if isinstance(item, dict) else item for item in hcps]

    if hcp_names is not None:
        warn = _apply_one(updated, hcp_names, _HCP_KEYS)
        if warn:
            warnings.append(f"hcp: {warn}")
    if account_names is not None:
        warn = _apply_one(updated, account_names, _ACCOUNT_KEYS)
        if warn:
            warnings.append(f"account: {warn}")

    return updated, warnings
