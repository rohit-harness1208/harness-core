"""Pure feature-access evaluation: no I/O, so every caller (the app endpoint,
``require_feature``, the admin "who gets it" / "test as user" views) decides
the same way from the same rows.

A flag is on for a user iff the feature's ``is_enabled`` master switch is on
AND (the user is a member of one of the feature's *active* groups OR the
user passes the feature's rule). Groups are checked first, so ``reason`` is
``group`` when both would match.

Copied from ``libs/feature_access/evaluator.py``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from control_plane.auth.domain.feature_access.rules import (
    matching_conditions,
    normalize_value,
)

REASON_RULE = "rule"
REASON_GROUP = "group"
REASON_NO_MATCH = "no_match"
REASON_SWITCHED_OFF = "switched_off"


@dataclass(frozen=True)
class UserContext:
    """The attributes a rule can target. ``user_id`` is ``users.id``."""

    user_id: str
    email: str
    tenant_id: str
    role: Optional[str] = None
    persona: Optional[str] = None
    sub_ta: tuple[str, ...] = ()
    name: Optional[str] = None

    def identity(self, identified_by: str) -> str:
        value = self.email if identified_by == "email" else self.user_id
        return normalize_value(value) if value else ""


@dataclass(frozen=True)
class GroupDef:
    id: uuid.UUID
    name: str
    identified_by: str
    members: frozenset[str]


@dataclass(frozen=True)
class FeatureDef:
    id: uuid.UUID
    feature_key: str
    name: str
    is_enabled: bool
    group_ids: tuple[uuid.UUID, ...]
    rule: Mapping[str, Any]


@dataclass
class Decision:
    feature_key: str
    enabled: bool
    reason: str
    matched: Optional[dict[str, Any]] = None
    # Every route by which the user gets the flag ("group:<name>",
    # "rule:<field>"), for the admin "who gets it" view.
    via: list[str] = field(default_factory=list)

    def explain(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "feature_key": self.feature_key,
            "enabled": self.enabled,
            "reason": self.reason,
        }
        if self.matched is not None:
            out["matched"] = self.matched
        return out


def _user_groups(
    user: UserContext, feature: FeatureDef, groups: Mapping[uuid.UUID, GroupDef]
) -> list[GroupDef]:
    hits = []
    for gid in feature.group_ids:
        group = groups.get(gid)
        # A group missing from ``groups`` is deleted (or belongs to another
        # tenant): the loader only returns active same-tenant groups.
        if group is None:
            continue
        ident = user.identity(group.identified_by)
        if ident and ident in group.members:
            hits.append(group)
    return hits


def evaluate_feature(
    user: UserContext,
    feature: FeatureDef,
    groups: Mapping[uuid.UUID, GroupDef],
) -> Decision:
    if not feature.is_enabled:
        return Decision(feature.feature_key, False, REASON_SWITCHED_OFF)

    via: list[str] = []
    matched: Optional[dict[str, Any]] = None
    reason = REASON_NO_MATCH

    group_hits = _user_groups(user, feature, groups)
    for g in group_hits:
        via.append(f"group:{g.name}")
    if group_hits:
        reason = REASON_GROUP
        matched = {"group_id": str(group_hits[0].id), "group_name": group_hits[0].name}

    rule = feature.rule or {}
    hits = matching_conditions(user, rule)
    if hits is not None:
        conditions = rule.get("conditions") or []
        for i in hits:
            tag = f"rule:{conditions[i]['field']}"
            if tag not in via:
                via.append(tag)
        if reason == REASON_NO_MATCH:
            reason = REASON_RULE
            if rule.get("match") == "all":
                matched = {"match": "all", "conditions": hits}
            else:
                matched = {"condition": hits[0], "field": conditions[hits[0]]["field"]}

    enabled = reason != REASON_NO_MATCH
    return Decision(feature.feature_key, enabled, reason, matched, via)


def evaluate_all(
    user: UserContext,
    features: Iterable[FeatureDef],
    groups: Mapping[uuid.UUID, GroupDef],
) -> list[Decision]:
    return [evaluate_feature(user, f, groups) for f in features]


def flags_for(
    user: UserContext,
    features: Iterable[FeatureDef],
    groups: Mapping[uuid.UUID, GroupDef],
) -> dict[str, bool]:
    return {d.feature_key: d.enabled for d in evaluate_all(user, features, groups)}


def users_with_feature(
    users: Sequence[UserContext],
    feature: FeatureDef,
    groups: Mapping[uuid.UUID, GroupDef],
) -> list[tuple[UserContext, Decision]]:
    """Every user the feature is on for, with how they get it."""
    if not feature.is_enabled:
        return []
    out = []
    for user in users:
        decision = evaluate_feature(user, feature, groups)
        if decision.enabled:
            out.append((user, decision))
    return out
