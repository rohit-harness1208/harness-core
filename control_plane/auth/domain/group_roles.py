"""Which role an Azure AD user gets from the groups they are in: the pure rule.

Copied from the end of ``libs.commons.auth.aad.resolve_role_from_groups``.
Reading the group map (tenant settings, then settings) and asking Graph which
groups the user is in are in ``services/group_roles.py``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence


def resolve_role(
    matched_group_ids: Iterable[str],
    group_role_map: Mapping[str, str],
    role_priority: Sequence[str],
) -> str | None:
    """The highest-priority role among the user's mapped groups.

    The first role in ``role_priority`` that any matched group maps to wins;
    if none of them is listed, the first matched group's role. None when no
    matched group is in the map.
    """
    matched_roles = [
        group_role_map[gid] for gid in matched_group_ids if gid in group_role_map
    ]
    if not matched_roles:
        return None

    for role in role_priority:
        if role in matched_roles:
            return role

    return matched_roles[0]
