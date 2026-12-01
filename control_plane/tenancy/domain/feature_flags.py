"""Feature-flag rules: is a ``tenant_settings`` flag record on for this user?

Pure functions, no database. A flag record is the plain ``setting_value``
dict of one ``tenant_settings`` row::

    {"status": "enabled", "method": "includes", "data": [...], "config": {...}}

``data`` has two shapes:

- a list of ids (strings): ``method`` decides. ``includes`` is on for listed
  ids, ``excludes`` for ids not listed, ``all`` for everyone; any other method
  is off. Ids match case-insensitively.
- a list of conditions (dicts with ``lhs``): every condition must pass and
  ``method`` is ignored. ``lhs`` names a user attribute (``email``,
  ``persona``, ``ta``, ``persona_ta``, ``sub_ta(s)`` or any key the client's
  user data carries), read through a ``UserAttributeSource``.

An enabled flag returns its ``config`` dict (``{}`` when it has none), so
callers test ``is not None``; an off flag returns ``None``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from libs.logging.logging import get_logger

from control_plane.tenancy.domain.user_attributes import UserAttributeSource

logger = get_logger(__name__)

# Condition lhs values that scope a flag by TA (alone or as a persona:TA pair).
TA_SCOPED_LHS = frozenset({"ta", "persona_ta"})


def _resolve_condition_lhs(
    lhs: str,
    tenant_id: str | None,
    user_id: str,
    attributes: dict[str, Any] | None = None,
    source: UserAttributeSource | None = None,
) -> Any:
    """A condition's ``lhs`` attribute for a user, best-effort: ``None`` on
    any failure. ``user_id`` is looked up as the source's provider user id.

    ``"email"`` is returned directly: callers that evaluate an email condition
    pass the login email as ``user_id``. ``attributes``, when given, are
    trusted already-resolved user data and ``source`` is not called."""
    logger.info(f"Resolve Condition LHS {lhs} - {user_id}")
    if lhs == "email":
        return user_id
    if not (tenant_id and user_id):
        return None
    if attributes is not None:
        data = attributes
    else:
        try:
            if source is None:
                raise LookupError("no user attribute source")
            data = source.get_user_data(tenant_id, user_id) or {}
        except Exception as e:
            logger.warning(f"[feature_flag] seeder lookup failed for lhs={lhs!r}: {e}")
            return None

    if lhs.lower() == "persona_ta":
        # Exact "PERSONA:TA" pair, e.g. "OS:ONC"; unknown if either is missing.
        persona = data.get("persona_code") or data.get("persona")
        ta = data.get("ta")
        return f"{persona}:{ta}" if persona and ta else None
    if lhs.lower() == "ta":
        return data.get("ta")
    if lhs == "persona":
        return data.get("persona") or data.get("persona_code")
    if lhs in ("sub_ta", "sub_tas"):
        sub_ta = data.get("sub_tas") or data.get("sub_ta")
        if isinstance(sub_ta, list):
            return sub_ta
        return [sub_ta] if sub_ta else []
    return data.get(lhs)


def _lower(value: Any) -> Any:
    return value.lower() if isinstance(value, str) else value


def _evaluate_condition(cond: dict[str, Any], resolved: Any) -> bool:
    """One ``{lhs, rhs, condition, value}`` entry against ``resolved``.

    ``rhs`` is made a list. ``contains`` means "rhs contains resolved", or,
    when resolved is a list (sub_tas), "any of rhs is in resolved". Strings
    compare case-insensitively."""
    rhs = cond.get("rhs")
    rhs_list = [_lower(r) for r in (rhs if isinstance(rhs, list) else [rhs])]
    condition = (cond.get("condition") or "contains").lower()
    expected = cond.get("value", True)
    resolved = (
        [_lower(r) for r in resolved]
        if isinstance(resolved, list)
        else _lower(resolved)
    )

    if condition == "contains":
        actual = (
            any(r in resolved for r in rhs_list)
            if isinstance(resolved, list)
            else resolved in rhs_list
        )
    else:
        logger.warning(f"[feature_flag] unknown condition '{condition}'")
        actual = False

    return actual == expected


def evaluate_flag_config_from_record(
    record: dict[str, Any] | None,
    user_id: str,
    tenant_id: str | None = None,
    *,
    attributes: dict[str, Any] | None = None,
    source: UserAttributeSource | None = None,
) -> dict[str, Any] | None:
    """The record's ``config`` if the flag is on for ``user_id``, else ``None``.

    A condition-shaped record needs ``tenant_id`` (without it the flag is off)
    and reads attributes from ``attributes`` or, failing that, ``source``.
    ``user_id`` still supplies the email for email conditions.
    """
    if not record:
        return None

    if record.get("status") != "enabled":
        return None

    method = record.get("method", "all")
    data: list = record.get("data") or []

    conditions = [d for d in data if isinstance(d, dict) and "lhs" in d]
    if conditions:
        if not tenant_id:
            return None
        for cond in conditions:
            resolved = _resolve_condition_lhs(
                cond["lhs"], tenant_id, user_id, attributes, source
            )
            # An unknown TA/pair must never satisfy a negative TA condition.
            if cond["lhs"].lower() in TA_SCOPED_LHS and not resolved:
                return None
            if not _evaluate_condition(cond, resolved):
                return None
        return record.get("config") or {}

    # Case-insensitive match so email-based flags work regardless of casing.
    data_lower = [str(d).lower() for d in data]
    user_id_lower = user_id.lower()

    if method == "includes":
        enabled = user_id_lower in data_lower
    elif method == "excludes":
        enabled = user_id_lower not in data_lower
    elif method == "all":
        enabled = True
    else:
        logger.warning(f"Unknown feature flag method '{method}'")
        enabled = False

    if not enabled:
        return None

    return record.get("config") or {}


def feature_flag_identities(user: Any) -> list[str]:
    """The identities a flag may target this caller by: the auth-broker sub,
    then the lowercased email.

    The email lets a rollout be seeded before a user's first login, when no
    sub exists yet. Duck-typed (``getattr``) so any user object works.
    """
    return [
        (getattr(user, "sub", "") or "").strip(),
        (getattr(user, "email", "") or "").strip().lower(),
    ]


def _is_verified(value: Any) -> bool:
    """``email_verified`` is a bool on some auth paths and the string
    ``"true"``/``"false"`` on others; the string ``"false"`` is truthy."""
    return value is True or str(value).strip().lower() == "true"


def allowlist_identities(user: Any) -> list[str]:
    """Like ``feature_flag_identities``, but the email counts only when the
    identity provider says it is verified (absent counts as unverified).

    For allowlist-only gates with no role check behind them, where a
    self-asserted address must not claim an allowlisted one.
    """
    sub, email = feature_flag_identities(user)
    if not _is_verified(getattr(user, "email_verified", False)):
        email = ""
    return [sub, email]


def evaluate_flag_config_for_identities(
    record: dict[str, Any] | None,
    identities: Sequence[str | None],
    tenant_id: str | None = None,
    *,
    source: UserAttributeSource | None = None,
) -> dict[str, Any] | None:
    """One record against several identities of the same caller.

    ``includes``, ``all`` and condition records are on when any identity
    matches. ``excludes`` needs every identity to pass, so a listed email
    cannot be bypassed through the caller's sub. Blank identities are skipped
    and repeats (any case) checked once; a caller with no identity is checked
    once against ``""``, so an ``all`` record stays on for them.
    """
    if not record:
        return None

    usable: list[str] = []
    seen: set[str] = set()
    for identity in identities:
        value = (identity or "").strip()
        if not value or value.lower() in seen:
            continue
        seen.add(value.lower())
        usable.append(value)
    if not usable:
        usable = [""]

    data = record.get("data") or []
    condition_shaped = any(isinstance(d, dict) and "lhs" in d for d in data)
    method = str(record.get("method", "all") or "").lower()

    if method == "excludes" and not condition_shaped:
        config: dict[str, Any] | None = None
        for identity in usable:
            config = evaluate_flag_config_from_record(
                record, identity, tenant_id, source=source
            )
            if config is None:
                return None
        return config

    for identity in usable:
        config = evaluate_flag_config_from_record(
            record, identity, tenant_id, source=source
        )
        if config is not None:
            return config
    return None


def evaluate_allowlist_flag_config_for_identities(
    record: dict[str, Any] | None,
    identities: Sequence[str | None],
    tenant_id: str | None = None,
    *,
    source: UserAttributeSource | None = None,
) -> dict[str, Any] | None:
    """Like ``evaluate_flag_config_for_identities``, but only a plain
    ``includes`` list of strings can be on; everything else fails closed.

    For gates where the allowlist is the whole access decision, so a
    hand-edited ``all``, ``excludes`` or condition record cannot widen it.
    """
    if not record or record.get("status") != "enabled":
        return None
    if record.get("method") != "includes":
        return None
    data = record.get("data") or []
    if not all(isinstance(entry, str) for entry in data):
        return None
    # No usable identity is off here: a stray blank entry must not match an
    # anonymous caller.
    usable = [i for i in identities if (i or "").strip()]
    if not usable:
        return None
    return evaluate_flag_config_for_identities(record, usable, tenant_id, source=source)


def is_ta_scoped(record: dict[str, Any] | None) -> bool:
    """Whether any condition of the record targets ``ta`` or ``persona_ta``."""
    return any(
        isinstance(cond, dict) and str(cond.get("lhs", "")).lower() in TA_SCOPED_LHS
        for cond in (record or {}).get("data") or []
    )


def crm_v2_flag_key(tenant: str) -> str:
    return f"crm_v2_{tenant}"


def hcp_hco_preselection_flag_key(tenant: str) -> str:
    return f"hcp_hco_preselection_{tenant}"


S2S_PIPELINE_FLAG_PREFIX = "s2s_pipeline"
S2S_PIPELINES = ("gpt_live", "realtime")
S2S_DEFAULT_PIPELINE = "gpt_live"
S2S_CALL_TYPES = ("pre_call", "post_call")


def s2s_flag_key(tenant: str, call_type: str) -> str:
    return f"{S2S_PIPELINE_FLAG_PREFIX}_{call_type}_{tenant}"


def normalize_tenant(tenant: str | None) -> str:
    """``tenant_settings.tenant_name`` is stored lowercase and matched exactly."""
    return (tenant or "").strip().lower()


def normalize_s2s_record(record: Any, flag: str) -> dict[str, Any] | None:
    """An S2S flag record made safe to evaluate, or ``None`` if its shape is wrong.

    ``status`` is stripped and lowercased so a hand-edited ``"Enabled"`` does
    not silently switch S2S off, and an unknown ``config.pipeline`` becomes
    the default pipeline (with a warning) instead of picking one by accident.
    """
    if record is not None and (
        not isinstance(record, dict)
        or not isinstance(record.get("data", []), (list, type(None)))
        or not isinstance(record.get("config", {}), (dict, type(None)))
    ):
        logger.warning("[feature_flag] %s has an invalid record shape, S2S off", flag)
        return None
    if isinstance(record, dict):
        record = {**record, "status": str(record.get("status") or "").strip().lower()}
        config = record.get("config")
        if isinstance(config, dict) and "pipeline" in config:
            pipeline = str(config.get("pipeline") or "").strip().lower()
            if pipeline not in S2S_PIPELINES:
                logger.warning(
                    f"[feature_flag] {flag} config.pipeline="
                    f"{config.get('pipeline')!r} is not one of {S2S_PIPELINES}; "
                    f"using {S2S_DEFAULT_PIPELINE!r}"
                )
                pipeline = S2S_DEFAULT_PIPELINE
            record = {**record, "config": {**config, "pipeline": pipeline}}
    return record
