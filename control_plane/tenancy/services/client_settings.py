"""The settings the apps load for a signed-in user: ``app_settings`` plus flags.

``resolve_client_settings`` is the body of the old ``GET /tenant/settings``
without HTTP: it returns ``None`` where the route answered 404 and lets
``FlagLookupError`` through where it answered 503. The tenant is always the
deployment's data tenant (``context.data_tenant``).

How the flags are composed (see ``services.feature_flags`` for precedence):

1. Start from ``app_settings`` (with the client's persona prompts).
2. OR-merge the ``config`` of each enabled per-user row, evaluated for the
   identity each key is keyed by: sub, provider user id or lowercased email.
   Later configs merge over earlier ones.
3. Set CRM v2, ``can_edit_summary`` and HCP/HCO pre-selection explicitly.
4. Set the flags with their own row explicitly from that row (sub or email,
   ``excludes`` ANDed), and the pre-call usage dashboard from the strict
   allowlist (verified email only).
5. Drop server-only keys.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel, ConfigDict

from control_plane.tenancy.domain.feature_flags import (
    allowlist_identities,
    evaluate_allowlist_flag_config_for_identities,
    feature_flag_identities,
)
from control_plane.tenancy.domain.server_only_settings import (
    strip_server_only_settings,
)
from control_plane.tenancy.domain.tenant_context import TenantContext
from control_plane.tenancy.services.feature_flags import (
    FeatureFlagService,
    FlagLookupError,
)
from control_plane.tenancy.services.tenant_settings import TenantSettingsService

# Matched on the auth-broker sub (and on email, below). Pre-seeding by email
# works before first login, when no sub exists. Safe only because these are
# includes-allowlists: OR-ing identities would invert an excludes row.
SUB_FLAG_KEYS = (
    "is_pre_call_enable",
    "is_compliance_dashboard_enabled",
    "is_exec_summary_dashboard_enabled",
    "is_crm_overview_enabled",
    "is_feature_extract_management_enabled",
    "is_flashcard_enabled",
    "is_leaderboard_enabled",
)
EMAIL_FLAG_KEYS = (
    "is_pre_call_enable",
    "is_compliance_dashboard_enabled",
    "is_exec_summary_dashboard_enabled",
    "is_post_call_available",
    "is_alerts_enabled",
    "is_crm_overview_enabled",
    "is_feature_extract_management_enabled",
    "is_flashcard_enabled",
    "is_leaderboard_enabled",
)
PROVIDER_USER_ID_FLAG_KEYS = (
    "is_post_call_available",
    "is_crm_integration_enabled",
    "is_alerts_enabled",
)
# Set explicitly from their own row (True/False), never from the merge: the
# merge can only turn a flag on, and the route gates read the row, not its
# config. An absent row is False.
EXPLICIT_FLAG_KEYS = (
    "is_crm_overview_enabled",
    "is_feature_extract_management_enabled",
    "is_flashcard_enabled",
    "is_leaderboard_enabled",
    "is_pre_call_reasoning_enabled",
    "is_precall_dictate_enabled",
    "is_onboarding_enabled",
)
# The pre-call usage dashboard has no role check behind it, so only a plain
# includes-allowlist of verified identities turns it on.
PRECALL_USAGE_FLAG_KEY = "is_precall_usage_dashboard_enabled"
# Fetched in the batch but not merged.
FETCH_ONLY_FLAG_KEYS = (
    "is_voice_bg_enabled",
    "is_onboarding_enabled",
    "is_precall_dictate_enabled",
    "is_pre_call_reasoning_enabled",
    PRECALL_USAGE_FLAG_KEY,
)


class Caller(BaseModel):
    """The signed-in user, as the flags see them."""

    model_config = ConfigDict(frozen=True)

    sub: str | None = None
    email: str | None = None
    email_verified: Any = False
    provider_user_id: str | None = None
    role: str | None = None


async def resolve_client_settings(
    context: TenantContext,
    caller: Caller,
    is_admin: bool,
    *,
    settings: TenantSettingsService,
    flags: FeatureFlagService,
) -> dict[str, Any] | None:
    """The caller's app settings with flags resolved; ``None`` if the tenant has none.

    ``is_admin`` is whether the caller holds a CRM admin role: admins skip a
    persona-scoped CRM v2 row but not a disabled one, and keep the v1 summary
    edit flow.
    """
    app_settings = settings.get_app_settings()
    if not app_settings:
        return None

    user_sub = caller.sub or ""
    user_email = (caller.email or "").strip().lower()
    provider_user_id = (caller.provider_user_id or "").strip().lower()

    # (flag_key, user_id) in order; later configs merge over earlier ones.
    flag_evaluations = (
        [(key, user_sub) for key in SUB_FLAG_KEYS]
        + [(key, provider_user_id) for key in PROVIDER_USER_ID_FLAG_KEYS]
        + [(key, user_email) for key in EMAIL_FLAG_KEYS]
    )
    all_keys = [key for key, _ in flag_evaluations] + list(FETCH_ONLY_FLAG_KEYS)
    records = await settings.get_settings(all_keys)

    result = copy.deepcopy(app_settings)
    for flag_key, user_id in flag_evaluations:
        config = flags.evaluate(records.get(flag_key), user_id)
        if config:
            result.setdefault("feature_flags", {}).update(config)

    # CRM v2 decides between the v2 "Draft in CRM" button and the v1 flow.
    try:
        crm_v2_on = await (
            flags.is_crm_v2_enabled_for_tenant()
            if is_admin
            else flags.is_crm_v2_enabled(
                user_email,
                provider_user_id=provider_user_id,
                raise_on_error=True,
            )
        )
    except FlagLookupError:
        raise  # Unknown eligibility must not advertise a switch back to v1.
    except Exception:
        crm_v2_on = False  # fail closed
    result_flags = result.setdefault("feature_flags", {})
    result_flags["is_crm_v2_enabled"] = bool(crm_v2_on)
    # The v1 summary edit flow is the only submit path without CRM v2.
    result_flags["can_edit_summary"] = bool(is_admin or not crm_v2_on)

    try:
        hcp_hco_on = await flags.is_hcp_hco_preselection_enabled(provider_user_id)
    except Exception:
        hcp_hco_on = False  # fail closed
    result_flags["is_hcp_hco_preselection_enabled"] = bool(hcp_hco_on)

    identities = feature_flag_identities(caller)
    for key in EXPLICIT_FLAG_KEYS:
        result_flags[key] = (
            flags.evaluate_for_identities(records.get(key), identities) is not None
        )
    result_flags[PRECALL_USAGE_FLAG_KEY] = (
        evaluate_allowlist_flag_config_for_identities(
            records.get(PRECALL_USAGE_FLAG_KEY),
            allowlist_identities(caller),
            context.data_tenant,
        )
        is not None
    )
    result_flags["is_voice_bg_enabled"] = (
        flags.evaluate_for_identities(records.get("is_voice_bg_enabled"), identities)
        is not None
    )

    return strip_server_only_settings(result)
