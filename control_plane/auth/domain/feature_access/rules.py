"""Feature access rules: the one definition of what a rule may contain.

A feature's ``rule`` is ``{"match": "any" | "all", "conditions": [{"field",
"op", "values"}]}``. :data:`RULE_FIELDS` is the single source for which fields
and operators exist: ``validate_rule`` (every admin write) and
``rule_schema`` (``GET /api/admin/feature_access/rule-schema``, which feeds
the panel's rule builder) both read it, so the panel can never offer a field
the backend rejects, or the other way round.

All comparisons are on stripped, lowercased strings: emails, roles, persona
codes (``personas.persona_code`` is stored upper-case, e.g. ``MSL``) and
sub-TAs (``persona_mapping.sub_tas``) are compared case-insensitively.

Copied from ``libs/feature_access/rules.py``; the role names are auth's copy.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from control_plane.auth.domain.roles import BASE_APPLICATION_ROLES

MATCH_VALUES = ("any", "all")

MAX_CONDITIONS = 50
MAX_VALUES_PER_CONDITION = 1000

# Simple, deliberately permissive shape check (one "@", a dot in the domain,
# no whitespace). Real deliverability is not our concern: the value only has to
# be comparable to ``users.email_id``.
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@dataclass(frozen=True)
class RuleField:
    name: str
    type: str  # "string" (user has one value) | "list" (user has many)
    ops: tuple[str, ...]
    # Fixed allowed values; ``None`` means free text or tenant data (persona
    # and sub_ta values come from the tenant's own tables at request time).
    values: Optional[tuple[str, ...]] = None


RULE_FIELDS: dict[str, RuleField] = {
    f.name: f
    for f in (
        RuleField("email", "string", ("in", "not_in")),
        RuleField("user_id", "string", ("in", "not_in")),
        RuleField(
            "role",
            "string",
            ("in", "not_in"),
            values=tuple(r.value for r in BASE_APPLICATION_ROLES),
        ),
        RuleField("persona", "string", ("in", "not_in")),
        RuleField("sub_ta", "list", ("contains_any", "not_in")),
    )
}

EMPTY_RULE: dict[str, Any] = {"match": "any", "conditions": []}


class RuleValidationError(ValueError):
    """A rule failed validation; ``path`` points at the offending part."""

    def __init__(self, message: str, path: str = "rule"):
        super().__init__(message)
        self.path = path


def normalize_value(value: Any) -> str:
    return str(value).strip().lower()


def is_valid_email(value: str) -> bool:
    return bool(EMAIL_RE.match(value))


def is_valid_user_id(value: str) -> bool:
    """``user_id`` everywhere in feature access is ``users.id`` (a UUID)."""
    try:
        uuid.UUID(value)
    except (ValueError, AttributeError, TypeError):
        return False
    return True


def validate_rule(rule: Any) -> dict[str, Any]:
    """Return the normalized rule, or raise :class:`RuleValidationError`.

    Normalization lowercases/strips every value and de-duplicates values while
    keeping their order, so what is stored is exactly what is compared.
    """
    if rule is None:
        return {"match": "any", "conditions": []}
    if not isinstance(rule, dict):
        raise RuleValidationError("rule must be an object")
    unknown = set(rule) - {"match", "conditions"}
    if unknown:
        raise RuleValidationError(f"unknown rule keys: {', '.join(sorted(unknown))}")

    match = rule.get("match", "any")
    if match not in MATCH_VALUES:
        raise RuleValidationError(
            f"match must be one of: {', '.join(MATCH_VALUES)}", "rule.match"
        )
    conditions = rule.get("conditions")
    if not isinstance(conditions, list):
        raise RuleValidationError("conditions must be an array", "rule.conditions")
    if len(conditions) > MAX_CONDITIONS:
        raise RuleValidationError(
            f"at most {MAX_CONDITIONS} conditions are allowed", "rule.conditions"
        )

    normalized = []
    for i, cond in enumerate(conditions):
        path = f"rule.conditions[{i}]"
        if not isinstance(cond, dict):
            raise RuleValidationError("condition must be an object", path)
        unknown = set(cond) - {"field", "op", "values"}
        if unknown:
            raise RuleValidationError(
                f"unknown condition keys: {', '.join(sorted(unknown))}", path
            )
        field = RULE_FIELDS.get(cond.get("field"))
        if field is None:
            raise RuleValidationError(
                f"field must be one of: {', '.join(RULE_FIELDS)}", f"{path}.field"
            )
        op = cond.get("op")
        if op not in field.ops:
            raise RuleValidationError(
                f"op for {field.name} must be one of: {', '.join(field.ops)}",
                f"{path}.op",
            )
        values = cond.get("values")
        if not isinstance(values, list) or not values:
            raise RuleValidationError(
                "values must be a non-empty array", f"{path}.values"
            )
        if len(values) > MAX_VALUES_PER_CONDITION:
            raise RuleValidationError(
                f"at most {MAX_VALUES_PER_CONDITION} values are allowed",
                f"{path}.values",
            )
        clean: list[str] = []
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise RuleValidationError(
                    "values must be non-empty strings", f"{path}.values"
                )
            v = normalize_value(value)
            if field.name == "email" and not is_valid_email(v):
                raise RuleValidationError(f"invalid email: {value}", f"{path}.values")
            if field.name == "user_id" and not is_valid_user_id(v):
                raise RuleValidationError(f"invalid user_id: {value}", f"{path}.values")
            if field.values is not None and v not in field.values:
                raise RuleValidationError(
                    f"{field.name} values must be among: {', '.join(field.values)}",
                    f"{path}.values",
                )
            if v not in clean:
                clean.append(v)
        normalized.append({"field": field.name, "op": op, "values": clean})
    return {"match": match, "conditions": normalized}


def rule_schema(dynamic_values: Optional[dict[str, Iterable[str]]] = None) -> dict:
    """The ``/rule-schema`` payload, built from :data:`RULE_FIELDS`.

    ``dynamic_values`` supplies tenant data for fields with no fixed list
    (persona, sub_ta). They are suggestions for the picker only: validation
    does not reject a persona/sub_ta the tenant has not mapped yet, so a rule
    can be prepared before the roster is loaded.
    """
    dynamic_values = dynamic_values or {}
    fields = []
    for field in RULE_FIELDS.values():
        entry: dict[str, Any] = {
            "name": field.name,
            "type": field.type,
            "ops": list(field.ops),
        }
        if field.values is not None:
            entry["values"] = list(field.values)
        elif field.name in dynamic_values:
            entry["values"] = sorted(
                {normalize_value(v) for v in dynamic_values[field.name] if v}
            )
        fields.append(entry)
    return {"match": list(MATCH_VALUES), "fields": fields}


def _user_values(user: Any, field: str) -> list[str]:
    raw = getattr(user, field, None)
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set, frozenset)):
        return [normalize_value(v) for v in raw if v]
    return [normalize_value(raw)] if str(raw).strip() else []


def condition_matches(user: Any, condition: dict[str, Any]) -> bool:
    """One condition against one user. A user with no value for the field
    never matches ``in``/``contains_any`` and always matches ``not_in``."""
    have = set(_user_values(user, condition["field"]))
    want = {normalize_value(v) for v in condition.get("values") or []}
    op = condition["op"]
    if op in ("in", "contains_any"):
        return bool(have & want)
    if op == "not_in":
        return not (have & want)
    return False


def matching_conditions(user: Any, rule: dict[str, Any]) -> Optional[list[int]]:
    """Indexes of the conditions that made the rule pass, or ``None``.

    ``any``: every condition that matched (at least one). ``all``: every
    condition, and all must match. A rule with no conditions never passes —
    for ``all`` that is deliberate, so an empty rule can never mean "everyone".
    """
    conditions = (rule or {}).get("conditions") or []
    if not conditions:
        return None
    hits = [i for i, c in enumerate(conditions) if condition_matches(user, c)]
    if (rule or {}).get("match", "any") == "all":
        return hits if len(hits) == len(conditions) else None
    return hits or None
