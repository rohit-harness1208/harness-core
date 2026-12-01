import asyncio
import os
import time
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import posthog
from fastapi import HTTPException

from libs.logging.logging import get_logger

logger = get_logger(__name__)

# Condition lhs values that scope a flag by TA (alone or as a persona:TA pair).
_TA_SCOPED_LHS = frozenset({"ta", "persona_ta"})


def _resolve_condition_lhs(
    lhs: str,
    tenant_id: Optional[str],
    user_id: str,
    attributes: Optional[Dict[str, Any]] = None,
) -> Any:
    """A condition's ``lhs`` attribute for a user, via the tenant's user seeder
    (e.g. ``"persona"``, ``"TA"``, ``"sub_ta"``) — best-effort, ``None`` on any failure.
    ``user_id`` is looked up as the seeder's ``provider_user_id`` key.

    ``"email"`` is special-cased: every caller that evaluates an email-scoped
    condition (e.g. ``is_crm_v2_enabled`` passes the login email as
    ``user_id``) already has the email in hand, so it's returned directly —
    no seeder round-trip, and no assumption that the seeder even carries an
    ``email`` field. Case handled uniformly in ``_evaluate_condition``."""
    logger.info(f"Resolve Condition LHS {lhs} - {user_id}")
    if lhs == "email":
        return user_id
    if not (tenant_id and user_id):
        return None
    if attributes is not None:
        data = attributes
    else:
        try:
            from libs.tenant_contract.registry import get_user_seeder_provider

            seeder = get_user_seeder_provider(tenant_id)
            data = seeder.get_user_data(tenant_id, user_id) or {}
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


def _evaluate_condition(cond: Dict[str, Any], resolved: Any) -> bool:
    """One ``{lhs, rhs, condition, value}`` entry against ``resolved`` (the lhs
    attribute's actual value for this user). ``rhs`` is normalized to a list;
    ``"contains"`` means "rhs contains resolved" (resolved is a scalar) or "any
    of rhs is in resolved" (resolved is itself a list, e.g. sub_tas).

    All string comparisons are case-insensitive (both sides lowercased) — an
    email condition must match regardless of casing, and this is harmless for
    non-string lhs values like ``persona``."""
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
    record: Optional[Dict[str, Any]],
    user_id: str,
    tenant_id: Optional[str] = None,
    *,
    attributes: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate a pre-fetched tenant flag *record* for *user_id* (no DB access).

    This is the single source of truth for the per-user matching logic. It
    takes a flag record (the ``setting_value`` JSON from the ``tenant_settings``
    table) that was already fetched and returns the record's ``config`` dict if
    the flag is enabled for the user, otherwise ``None``.

    ``data`` has two shapes:
      - a plain id list (strings) -> ``method`` governs matching:
          - "includes"  -> enabled iff user_id (lowercased) in data
          - "excludes"  -> enabled iff user_id (lowercased) not in data
          - "all"       -> always enabled
          - unknown     -> not enabled (and logged)
      - a condition list (dicts with ``"lhs"``) -> attribute-based targeting
        (e.g. persona-scoped rollout), resolved via the tenant's user seeder.
        ALL conditions must pass (AND) for the flag to be enabled; ``method``
        is ignored entirely in this shape. Requires ``tenant_id`` — a
        condition-shaped record evaluated without one never matches.

    ``attributes`` optionally supplies trusted, already-resolved user data;
    ``user_id`` still supplies the email for email conditions. This keeps the
    provider lookup key separate from the rep's email in CRM targeting.

    ``None``/empty record or ``status != "enabled"`` -> ``None``. Id-list
    matching is case-insensitive so email-based flags work regardless of casing.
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
                cond["lhs"], tenant_id, user_id, attributes
            )
            # An unknown TA/pair must never satisfy a negative TA condition.
            if cond["lhs"].lower() in _TA_SCOPED_LHS and not resolved:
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


def feature_flag_identities(user: Any) -> List[str]:
    """The identities a tenant feature flag may target this caller by, in the
    order the tenant-settings route evaluates them: the auth-broker sub first,
    then the lowercased email.

    The email is in the list because ``auth_broker_sub`` only exists after a
    user's first login, so a sub-only allowlist forces "sign up first, then we
    grant" — the business team cannot pre-seed access, because it does not know
    the sub. An email list *can* be seeded from the directory before first
    login, while existing sub entries keep matching, so no backfill of a
    historical data list is needed. Exactly the treatment
    ``is_post_call_available`` / ``is_pre_call_enable`` get in
    ``tenant/routes/tenant.py``.

    Duck-typed on purpose (``getattr``): this module deliberately imports no
    auth types, and the callers pass a ``libs.commons.auth.cognito.User``.

    Shared by ``libs.commons.admin_gate.require_feature_enabled`` (the route
    gate) and the tenant-settings route (what the frontend shows), so both
    resolve a flag from the same identities. A divergence there is a nav item
    that 404s when clicked, or a hidden nav item over a live endpoint.
    """
    return [
        (getattr(user, "sub", "") or "").strip(),
        (getattr(user, "email", "") or "").strip().lower(),
    ]


def _is_verified(value: Any) -> bool:
    """``email_verified`` arrives as a bool from some auth paths and as the
    string ``"true"``/``"false"`` from others (bearer claims), so compare
    explicitly: the string ``"false"`` is truthy."""
    return value is True or str(value).strip().lower() == "true"


def allowlist_identities(user: Any) -> List[str]:
    """The identities an ALLOWLIST-ONLY gate may match this caller by.

    Same as :func:`feature_flag_identities`, except the email counts only when
    the identity provider says it is VERIFIED. The general helper trusts the
    email as presented, which is acceptable for a feature toggle; a gate with no
    role check behind it, in front of other people's conversations, must not let
    an unverified or self-asserted address claim an allowlisted one. The sub is
    always usable. An absent ``email_verified`` counts as unverified (fail
    closed). Shared by the route gate and the tenant-settings route so the nav
    item and the 404 cannot disagree.
    """
    sub, email = feature_flag_identities(user)
    if not _is_verified(getattr(user, "email_verified", False)):
        email = ""
    return [sub, email]


def feature_flag_tenant_key(user: Any) -> str:
    """The tenant key a tenant feature flag is resolved under, for this caller.

    The companion to :func:`feature_flag_identities`: identities say *who* the
    flag is evaluated for, this says *whose* ``tenant_settings`` row is read.
    Both the route gate (``libs.commons.admin_gate``) and the tenant-settings
    route resolve it here so the nav item and the 404 gate cannot key off
    different tenants — ``TenantSetting.tenant_name`` is compared with exact,
    case-sensitive ``==`` and nothing in the repository layer normalizes, so a
    casing or precedence difference between the two call sites reads a
    *different row* and the flag silently disagrees with itself.

    One precedence rule, defined only here: the deploy's ``TENANT_NAME`` first,
    then the caller's JWT ``tenant_id``, lowercased and stripped. This is the
    rule the admin gate already applied, so the authoritative 404 path keeps its
    behaviour; changing the order is a one-line change in one place.

    Duck-typed (``getattr``) for the same reason as
    :func:`feature_flag_identities`: this module imports no auth types.

    Returns ``""`` when there is no tenant context at all — callers decide
    whether that is a 400 (see ``admin_gate.require_tenant``) or simply a flag
    that cannot resolve.
    """
    tenant = os.getenv("TENANT_NAME") or getattr(user, "tenant_id", "") or ""
    return tenant.strip().lower()


def evaluate_flag_config_for_identities(
    record: Optional[Dict[str, Any]],
    identities: Sequence[Optional[str]],
    tenant_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate ONE already-fetched flag *record* against several identities of
    the SAME caller (auth-broker sub, email, ...), combining them per the
    record's targeting method. No DB access.

    - ``includes`` / ``all`` / attribute conditions -> OR: the first identity
      that matches enables the flag. This is what makes email-based targeting
      work at all — see :func:`feature_flag_identities`.
    - ``excludes`` -> AND: every identity must pass. A denylist has to close the
      flag when *any* of the caller's identities is on it; OR-ing would invert
      it, because the caller's other identity is absent from the list, "passes",
      and the exclusion is silently bypassed. That is the caveat the OR-only
      evaluation in ``tenant/routes/tenant.py`` documents, handled here instead.

    ``method`` is ignored for condition-shaped records (the engine ANDs their
    conditions and never looks at ``method``), so those always combine as OR.

    Empty/blank identities are skipped, and repeated ones (case-insensitively)
    are evaluated once. A caller with *no* usable identity is still evaluated
    once, against ``""``, so an identity-independent ``method="all"`` record
    stays on for them rather than failing closed.

    Returns the record's ``config`` dict when enabled, else ``None``. Callers
    must test ``is not None``: an enabled flag that carries no ``config`` yields
    an empty dict, which is falsy but still means "enabled".
    """
    if not record:
        return None

    usable: List[str] = []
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
        config: Optional[Dict[str, Any]] = None
        for identity in usable:
            config = evaluate_flag_config_from_record(record, identity, tenant_id)
            if config is None:
                return None
        return config

    for identity in usable:
        config = evaluate_flag_config_from_record(record, identity, tenant_id)
        if config is not None:
            return config
    return None


def evaluate_allowlist_flag_config_for_identities(
    record: Optional[Dict[str, Any]],
    identities: Sequence[Optional[str]],
    tenant_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Like :func:`evaluate_flag_config_for_identities`, but ONLY for a plain
    ``includes`` allowlist — everything else fails closed.

    For a surface with no role or ACL-scope check behind it, where the allowlist
    is the whole access decision. The general evaluator is deliberately
    permissive: ``method="all"`` opens the flag to the entire tenant,
    ``"excludes"`` to everyone not listed, and attribute conditions to whoever
    resolves to a persona. Each is right for a feature toggle and wrong for a
    gate that exposes other people's conversations, so a hand-edited row cannot
    widen it by accident. Requires ALL of: ``status == "enabled"``,
    ``method == "includes"`` and ``data`` made only of strings.

    Matching, case-insensitivity and the "enabled but no ``config``" empty dict
    are inherited from the general evaluator. Callers test ``is not None``.
    """
    if not record or record.get("status") != "enabled":
        return None
    if record.get("method") != "includes":
        return None
    data = record.get("data") or []
    if not all(isinstance(entry, str) for entry in data):
        return None
    # The general evaluator checks a caller with NO usable identity once against
    # ``""`` so an identity-independent ``all`` record stays on for them. Here
    # that would let a stray blank entry in the list match an anonymous caller.
    usable = [i for i in identities if (i or "").strip()]
    if not usable:
        return None
    return evaluate_flag_config_for_identities(record, usable, tenant_id)


async def get_tenant_feature_flag_config_for_identities(
    feature_key: str,
    identities: Sequence[Optional[str]],
    tenant_name: str,
) -> Optional[Dict[str, Any]]:
    """One DB read for *feature_key*, evaluated against every identity of the
    caller via :func:`evaluate_flag_config_for_identities`.

    The multi-identity counterpart of :func:`is_tenant_feature_enabled`, which
    takes a single ``user_id`` and would need one query per identity. Fails
    closed (``None``) on any error, like every other gate in this module.
    """
    from libs.database.tenant_settings_repository import get_tenant_setting_async

    try:
        record = await get_tenant_setting_async(tenant_name, feature_key)
        return evaluate_flag_config_for_identities(record, identities, tenant_name)
    except Exception as e:
        logger.error(
            f"Error evaluating tenant feature flag '{feature_key}' "
            f"in tenant '{tenant_name}': {e}"
        )
        return None


class TenantFeatureFlag:
    """DB-backed feature flag using the tenant_settings table."""

    async def is_enabled(
        self, feature_key: str, user_id: str, tenant_name: str
    ) -> bool:
        """Check whether *feature_key* is enabled for *user_id* in *tenant_name*."""
        from libs.database.tenant_settings_repository import get_tenant_setting_async

        try:
            config = await get_tenant_setting_async(tenant_name, feature_key)
            if not config:
                logger.debug(
                    f"No tenant feature flag '{feature_key}' found for tenant '{tenant_name}'"
                )
                return False
            # evaluate_flag_config_from_record is the single source of truth for
            # the status check and per-user matching (includes/excludes/all, or
            # attribute conditions).
            return (
                evaluate_flag_config_from_record(config, user_id, tenant_name)
                is not None
            )

        except Exception as e:
            logger.error(
                f"Error checking tenant feature flag '{feature_key}' "
                f"for user '{user_id}' in tenant '{tenant_name}': {e}"
            )
            return False

    async def get_config_if_enabled(
        self, feature_key: str, user_id: str, tenant_name: str
    ) -> Optional[Dict[str, Any]]:
        """Return the flag record's config dict if the flag is enabled for the user."""
        from libs.database.tenant_settings_repository import get_tenant_setting_async

        try:
            record = await get_tenant_setting_async(tenant_name, feature_key)
            # evaluate_flag_config_from_record is the single source of truth for
            # the status check and per-user matching.
            return evaluate_flag_config_from_record(record, user_id, tenant_name)

        except Exception as e:
            logger.error(
                f"Error fetching config for tenant feature flag '{feature_key}' "
                f"for user '{user_id}' in tenant '{tenant_name}': {e}"
            )
            return None


tenant_feature_flag = TenantFeatureFlag()


async def is_tenant_feature_enabled(
    feature_key: str, user_id: str, tenant_name: str
) -> bool:
    """Check a DB-backed tenant feature flag. Returns False on any error."""
    return await tenant_feature_flag.is_enabled(feature_key, user_id, tenant_name)


class CrmV2LookupError(HTTPException):
    """Eligibility is unknown: callers must not interpret this as a v1 rollout."""

    def __init__(self):
        super().__init__(
            status_code=503,
            detail="CRM availability could not be checked. Please retry.",
            headers={"Retry-After": "5"},
        )


async def is_crm_v2_enabled(
    tenant: str,
    email: str,
    *,
    is_admin: bool = False,
    provider_user_id: Optional[str] = None,
    raise_on_error: bool = False,
) -> bool:
    """Evaluate CRM v2 access from ``tenant_settings.crm_v2_<tenant>``.

    A TA- or persona_ta-scoped record is authoritative: neither the PostHog/env flag
    nor an admin role can override its conditions. For an admin acting on
    behalf of a rep, the caller passes the selected rep's provider ID.
    Persona and TA come from the tenant user seeder, never session metadata.
    Records without TA retain the legacy DB-or-PostHog and admin behaviour.
    CRM endpoints opt into retryable lookup errors with ``raise_on_error``.
    Existing callers retain their PostHog/env fallback on lookup failures.
    """
    from libs.database.tenant_settings_repository import get_tenant_setting_async

    flag = f"crm_v2_{tenant}"
    try:
        record = await get_tenant_setting_async(tenant, flag)
        ta_scoped = any(
            isinstance(cond, dict)
            and str(cond.get("lhs", "")).lower() in _TA_SCOPED_LHS
            for cond in (record or {}).get("data") or []
        )
        if ta_scoped:
            if record.get("status") != "enabled":
                return False
            from libs.tenant_contract.registry import get_user_seeder_provider

            identity = provider_user_id or email
            if not identity:
                return False
            attributes = (
                await asyncio.to_thread(
                    get_user_seeder_provider(tenant).get_user_data, tenant, identity
                )
                or {}
            )
            # AAD provider IDs can be short unix IDs, not email addresses.
            # Resolve once by that ID, then evaluate email and attributes
            # independently (including when HQ represents another rep).
            return (
                evaluate_flag_config_from_record(
                    record,
                    attributes.get("email") or email,
                    tenant,
                    attributes=attributes,
                )
                is not None
            )
        if is_admin:
            return True
        if (
            await asyncio.to_thread(
                evaluate_flag_config_from_record, record, email, tenant
            )
            is not None
        ):
            return True
    except Exception as e:
        logger.warning(f"[feature_flag] CRM v2 access lookup failed: {e}")
        if raise_on_error:
            raise CrmV2LookupError() from e
    return is_enabled(flag, email)


async def is_hcp_hco_preselection_enabled(tenant: str, user_id: str) -> bool:
    """HCP/HCO pre-selection gate for a tenant/user — DB-backed tenant flag
    (``tenant_settings.hcp_hco_preselection_<tenant>``), tenant-suffixed the
    same way as ``crm_v2_<tenant>`` (see ``is_crm_v2_enabled`` above), so
    both flags' DB rows look and operate the same way. No PostHog/env
    fallback (unlike CRM v2) — this flag doesn't need a local-dev cutover
    override. Shared by ``vapi/services/vapi_proxy_service.create_web_call``
    (backend enforcement — defense in depth even if a stale FE build still
    sends the payload) and ``tenant/routes/tenant.py`` (FE flag surfacing),
    so both sides read the exact same DB row."""
    flag = f"hcp_hco_preselection_{tenant}"
    return await is_tenant_feature_enabled(flag, user_id, tenant)


S2S_PIPELINE_FLAG_PREFIX = "s2s_pipeline"
S2S_PIPELINES = ("gpt_live", "realtime")
S2S_DEFAULT_PIPELINE = "gpt_live"
_S2S_FLAG_TTL_SECONDS = 30.0
_S2S_FLAG_ERROR_TTL_SECONDS = 5.0
# scoped flag key -> (expires_at, tenant_settings record or None)
_s2s_record_cache: Dict[str, Tuple[float, Optional[Dict[str, Any]]]] = {}


def _normalize_tenant(tenant: Optional[str]) -> str:
    # tenant_settings.tenant_name is matched case-sensitively and stored
    # lowercase, but not every caller normalizes (the transcript step falls back
    # to the raw TENANT_NAME env), so do it here once.
    return (tenant or "").strip().lower()


def _s2s_record(tenant: str, call_type: str = "pre_call") -> Optional[Dict[str, Any]]:
    """Read only this call type's row; missing rows and errors fail closed."""
    if call_type not in ("pre_call", "post_call"):
        return None
    flag = f"{S2S_PIPELINE_FLAG_PREFIX}_{call_type}_{tenant}"
    cache_key = flag
    now = time.monotonic()
    cached = _s2s_record_cache.get(cache_key)
    if cached and now < cached[0]:
        return cached[1]

    from libs.database.tenant_settings_repository import get_tenant_setting_by_key

    try:
        record = get_tenant_setting_by_key(tenant, flag)
    except Exception as e:
        logger.warning(f"[feature_flag] {flag} lookup failed, S2S off: {e}")
        _s2s_record_cache[cache_key] = (now + _S2S_FLAG_ERROR_TTL_SECONDS, None)
        return None
    if record is not None and (
        not isinstance(record, dict)
        or not isinstance(record.get("data", []), (list, type(None)))
        or not isinstance(record.get("config", {}), (dict, type(None)))
    ):
        logger.warning("[feature_flag] %s has an invalid record shape, S2S off", flag)
        record = None
    if isinstance(record, dict):
        # Tolerate "Enabled" / " enabled " so a hand-edited row cannot silently
        # switch S2S off; the evaluator compares status exactly.
        record = {**record, "status": str(record.get("status") or "").strip().lower()}
        config = record.get("config")
        if isinstance(config, dict) and "pipeline" in config:
            # A typo here must not silently pick a pipeline: normalize, and
            # warn (once per cache refresh) when it is not a known one.
            pipeline = str(config.get("pipeline") or "").strip().lower()
            if pipeline not in S2S_PIPELINES:
                logger.warning(
                    f"[feature_flag] {flag} config.pipeline="
                    f"{config.get('pipeline')!r} is not one of {S2S_PIPELINES}; "
                    f"using {S2S_DEFAULT_PIPELINE!r}"
                )
                pipeline = S2S_DEFAULT_PIPELINE
            record = {**record, "config": {**config, "pipeline": pipeline}}
    _s2s_record_cache[cache_key] = (now + _S2S_FLAG_TTL_SECONDS, record)
    return record


def get_s2s_pipeline_config(
    tenant: Optional[str], email: Optional[str], call_type: str = "pre_call"
) -> Optional[Dict[str, Any]]:
    """S2S options for a user and call type, or None for the classic pipeline.

    Voice builders pass ``pre_call`` or ``post_call`` to read independent
    ``s2s_pipeline_<call_type>_<tenant>`` rows. Missing rows, explicit off,
    targeting misses and DB errors fail closed. The old combined row is never
    read at runtime; migration copies it into both new rows once.

    Options: ``pipeline`` (gpt_live/realtime) and ``transcriber_model``.
    Rows are cached for 30s (5s on lookup failure); ongoing calls keep their
    original pipeline. No environment or PostHog override is consulted.
    """
    tenant = _normalize_tenant(tenant)
    if not tenant:
        return None
    try:
        return evaluate_flag_config_from_record(
            _s2s_record(tenant, call_type), (email or "").strip(), tenant
        )
    except Exception:
        logger.warning(
            "[feature_flag] S2S evaluation failed tenant=%s call_type=%s, S2S off",
            tenant,
            call_type,
        )
        return None


SIMULATION_EXECUTION_TYPE = "simulation"


def is_hipaa_compliance_enabled(execution_type: Optional[str]) -> bool:
    """Whether VAPI's ``compliancePlan.hipaaEnabled`` should be on for this call.

    Defaults to True (HIPAA on) for every real call. Only turned off when
    ``execution_type`` (sent by the client on the ``POST /api/call/web``
    ``assistant`` payload) marks this as a sim/eval run — vox skips its own
    end-of-call S3 report save whenever it sees HIPAA on, and the eval judge
    has nothing to read without that report.

    ``execution_type`` is client-supplied on the SAME endpoint real production
    traffic uses, with no auth/role check of its own — so this is additionally
    gated on ``ENVIRONMENT == "dev"``, matching exactly where the sim/eval
    infrastructure this flag exists for is actually allowed to run (vox's own
    ``VOX_SIM_USER_ENABLED`` gate is dev-only; see ``get_realtime_config`` for
    the same pattern). Outside dev, HIPAA can never be turned off by this
    flag, regardless of what a caller sends — closes a real gap where any
    authenticated caller could otherwise disable HIPAA on a genuine
    production call just by sending ``execution_type: "simulation"``.

    Any other value, no execution_type at all (the normal case), or any
    non-dev environment, leaves HIPAA on. Shared by
    ``vapi_utils.assist_agent_config`` and ``vapi_utils.post_call_agent_config``.
    """
    if execution_type != SIMULATION_EXECUTION_TYPE:
        return True
    return os.environ.get("ENVIRONMENT") != "dev"


async def is_crm_v2_enabled_for_tenant(tenant: str) -> bool:
    """Whether CRM v2 is on at the TENANT level — the ``crm_v2_<tenant>`` flag record
    exists and is ``status == "enabled"``, IGNORING per-user / persona targeting.

    For admins (no ``persona_mapping`` row): they must bypass a persona-scoped condition
    that would otherwise gate them out, but they are STILL bound by whether the tenant
    has v2 turned on at all — an absent or disabled flag returns False (NOT an
    unconditional True). Falls back to the env/PostHog cutover (tenant-wide, no user).
    """
    flag = f"crm_v2_{tenant}"
    try:
        from libs.database.tenant_settings_repository import get_tenant_setting_async

        record = await get_tenant_setting_async(tenant, flag)
        if record and record.get("status") == "enabled":
            return True
    except Exception:
        pass  # DB unavailable → fall through to the env/PostHog cutover
    return is_enabled(flag, "")


async def get_tenant_feature_flag_config(
    feature_key: str, user_id: str, tenant_name: str
) -> Optional[Dict[str, Any]]:
    """Return a DB-backed flag config when enabled for the user."""
    return await tenant_feature_flag.get_config_if_enabled(
        feature_key, user_id, tenant_name
    )


def evaluate_tenant_feature_flag_config(
    record: Optional[Dict[str, Any]],
    user_id: str,
    tenant_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate an already-fetched tenant flag *record* for *user_id* (no DB).

    Thin module-level wrapper around :func:`evaluate_flag_config_from_record`
    so callers that batch-fetch flag records can reuse the exact matching logic
    that :meth:`TenantFeatureFlag.get_config_if_enabled` applies, without
    issuing a per-key query. ``tenant_id`` is required for attribute-condition
    records (e.g. persona-scoped rollout) — omit only for plain id-list flags.
    """
    return evaluate_flag_config_from_record(record, user_id, tenant_id)


class FeatureFlagging:
    def __init__(self):
        self.api_key = os.getenv("POSTHOG_API_KEY")
        self.host = os.getenv("POSTHOG_HOST", "https://us.posthog.com")

        if not self.api_key:
            raise ValueError("POSTHOG_API_KEY environment variable is required")

        posthog.api_key = self.api_key
        posthog.host = self.host

    def is_enabled(
        self,
        key: str,
        user_email: str,
        user_properties: Optional[Dict[str, Any]] = None,
    ) -> bool:
        # Local/dev escape hatch: honor `FF_<KEY>=true|false` from the env
        # before hitting PostHog. Lets devs flip flags without editing the
        # PostHog dashboard, and keeps CI deterministic. Env wins over remote.
        env_override = os.getenv(f"FF_{key.upper()}")
        if env_override is not None:
            enabled = env_override.strip().lower() in ("1", "true", "yes", "on")
            logger.info(
                f"Feature flag '{key}' overridden by FF_{key.upper()}={env_override!r} → {enabled}"
            )
            return enabled

        try:
            distinct_id = user_email
            properties = user_properties or {}

            return posthog.feature_enabled(
                key=key, distinct_id=distinct_id, person_properties=properties
            )
        except Exception as e:
            logger.error(
                f"Error checking feature flag '{key}' for user '{user_email}': {e}"
            )
            return False


feature_flagging = FeatureFlagging()


def is_enabled(
    key: str, user_email: str, user_properties: Optional[Dict[str, Any]] = None
) -> bool:
    return feature_flagging.is_enabled(key, user_email, user_properties)


def feature_flag_required(
    feature_key: str,
    user_property: str = "user_email",
    disabled_message: str = None,
    status_code: int = 403,
):
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                user_identifier = None

                if user_property in kwargs:
                    user_identifier = kwargs[user_property]

                for arg in args:
                    if hasattr(arg, "headers") and hasattr(arg, "json"):
                        request = arg
                        if user_property == "user_email":
                            user_identifier = request.headers.get(
                                "x-user-email"
                            ) or request.headers.get("user-email")
                        elif user_property == "user_id":
                            user_identifier = request.headers.get(
                                "x-user-id"
                            ) or request.headers.get("user-id")

                        if hasattr(request, "json") and request.json:
                            try:
                                body = await request.json()
                                if user_property in body:
                                    user_identifier = body[user_property]
                            except:
                                pass
                        break

                if not user_identifier:
                    logger.warning(
                        f"Could not extract user identifier '{user_property}' for feature flag '{feature_key}'"
                    )
                    message = (
                        disabled_message or f"Feature '{feature_key}' is not available."
                    )
                    raise HTTPException(status_code=status_code, detail=message)

                if not is_enabled(feature_key, str(user_identifier)):
                    logger.info(
                        f"Feature flag '{feature_key}' is disabled for user '{user_identifier}'"
                    )
                    message = (
                        disabled_message
                        or "This feature is not available for your account. Please contact support if you need access."
                    )
                    raise HTTPException(status_code=status_code, detail=message)

                logger.debug(
                    f"Feature flag '{feature_key}' is enabled for user '{user_identifier}'"
                )
                return await func(*args, **kwargs)

            except HTTPException:
                raise
            except Exception as e:
                logger.error(
                    f"Error in feature flag decorator for '{feature_key}': {e}"
                )
                message = disabled_message or "Feature access could not be verified."
                raise HTTPException(status_code=status_code, detail=message)

        return wrapper

    return decorator


def check_feature_enabled(
    feature_key: str,
    user_identifier: str,
    user_properties: Optional[Dict[str, Any]] = None,
) -> bool:
    return is_enabled(feature_key, user_identifier, user_properties)
