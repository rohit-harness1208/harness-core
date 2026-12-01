"""Composite owner-key for saved Custom Target Lists (backend #1416).

A saved list is scoped on TWO dimensions, both encoded into the existing
free-text ``rep_target_lists.user_id`` column (no schema change):

- **acting account** — the logged-in Cognito ``sub`` (isolation: an admin
  testing against a rep gets their own sandbox and never touches the real
  rep's rows).
- **tagged rep** — the ``provider_user_id`` the list was built for.

``user_id = "{account_sub}::{provider_user_id}"``

This is the single place the key is composed, so the three writers/readers —
the REST service, the text/chat tool wiring (``agent.py``), and the voice/VAPI
wiring (``config.build_tool_args``) — cannot drift. The repository still only
does ``lower(user_id) IN (...)``, so the composite string works unchanged and
the same index applies.
"""

from __future__ import annotations

from typing import Optional

# Separator between the two dimensions. ``::`` does not appear in a Cognito sub
# or a provider handle, so the composite is unambiguous. The repository matches
# case-insensitively (``lower(user_id)``), so casing of either half is irrelevant.
OWNER_KEY_SEP = "::"


def compose_owner_key(
    account_sub: Optional[str], provider_user_id: Optional[str]
) -> Optional[str]:
    """Compose ``"{account_sub}::{provider_user_id}"``.

    Returns ``None`` when either dimension is missing so callers fail closed
    (no owner -> no write, and an empty read scope -> no rows) rather than
    silently collapsing to a rep-only key that would leak across accounts.
    """
    acct = (account_sub or "").strip()
    prov = (provider_user_id or "").strip()
    if not acct or not prov:
        return None
    return f"{acct}{OWNER_KEY_SEP}{prov}"
