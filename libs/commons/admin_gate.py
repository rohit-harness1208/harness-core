"""Shared route gating for the system-admin-only admin surfaces.

Three packages use it — ``crm_overview``, ``storage_browser`` and
``feature_extract_admin`` — so it lives here rather than in any feature module. Three independent gates, applied in
this order by every handler:

1. ``@PermissionManager(scope="manage_system", scope_store="ADMIN")`` (on the
   handler itself) — the ACL scope check.
2. :func:`require_system_admin` — an explicit role check. The scope grant is
   *data*: it lives in Postgres ``roles.allowedScopes`` and is mirrored into
   Redis, so an operator can hand ``admin.system`` to a lesser role and
   silently widen this surface. The role check makes system-admin-only a hard
   guarantee.
3. :func:`require_feature_enabled` — the tenant feature flag, answering **404**
   when off (not 403: a disabled feature shouldn't confirm the surface exists).

Nothing here adds a scope or touches role seeding — no existing access changes.
"""

from typing import Optional

from fastapi import HTTPException

from libs.acls.acl_constants import BASE_APPLICATION_ROLES
from libs.commons.auth.cognito import User
from libs.logging.logging import get_logger

logger = get_logger(__name__)

# One overall flag for the CRM Overview surface, independent of the CRM v2 flag
# (`crm_v2_<tenant>` / `is_crm_v2_enabled`): not derived from it, never falls
# back to it, and the two may be on or off in any combination.
CRM_OVERVIEW_FLAG_KEY = "is_crm_overview_enabled"

# The admin Feature Extract (JSON) management page: view / upload / back up the
# feature-extraction spec JSONs in S3. Its own flag, independent of the CRM
# Overview flag — the two may be on or off in any combination.
FEATURE_EXTRACT_MANAGEMENT_FLAG_KEY = "is_feature_extract_management_enabled"

# The pre-call usage dashboard: per-rep adoption numbers plus a reviewable view of
# the conversations behind them. Unlike the two flags above it has NO role or
# ACL-scope check — the flag's email allowlist is the whole access decision — so
# it is evaluated with :func:`require_allowlist_feature_enabled`, which refuses
# anything but a plain ``includes`` allowlist.
PRECALL_USAGE_FLAG_KEY = "is_precall_usage_dashboard_enabled"


def require_system_admin(user: User) -> User:
    """403 unless the caller holds the system-admin role itself."""
    if getattr(user, "role", None) != BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value:
        raise HTTPException(
            status_code=403,
            detail="Access denied: this view is restricted to system admins.",
        )
    return user


def require_tenant(user: User) -> str:
    """The deploy's tenant key, normalized the way the CRM write path stores it.

    ``crm_call_records.tenant`` is written ``.strip().lower()``-normalized
    (integrations/v2/routes/crm.py), so a differently-cased value here makes
    every join silently return nothing instead of erroring. 400 when there is
    no tenant context at all.

    The resolution itself lives in
    :func:`libs.feature_flagging.feature_flagging.feature_flag_tenant_key` —
    one precedence rule, shared with the tenant-settings route, so the flag
    behind this gate and the flag behind the nav item read the same
    ``tenant_settings`` row. This function only adds the 400.
    """
    from libs.feature_flagging.feature_flagging import feature_flag_tenant_key

    tenant = feature_flag_tenant_key(user)
    if not tenant:
        raise HTTPException(
            status_code=400, detail="Tenant context missing from session"
        )
    return tenant


async def require_feature_enabled(
    flag_key: str, tenant: str, user: User, *, label: Optional[str] = None
) -> None:
    """404 unless *flag_key* is enabled for this tenant/user.

    Evaluated through the existing feature-flagging engine (one
    ``tenant_settings`` row, ``status``/``method``/``data``/``config``) against
    every identity in
    :func:`libs.feature_flagging.feature_flagging.feature_flag_identities` — the
    auth-broker sub and the lowercased email — so a rollout can be seeded by
    email before the user has ever logged in (an ``auth_broker_sub`` does not
    exist until then). One DB read covers all identities, and the record's own
    targeting method decides how they combine: ``includes``/``all``/conditions
    OR, ``excludes`` ANDs so a denylisted email cannot be bypassed via the sub.
    See
    :func:`libs.feature_flagging.feature_flagging.evaluate_flag_config_for_identities`.

    The tenant-settings route resolves the frontend's copy of this flag through
    the same two helpers, so the nav item and this gate cannot disagree.
    """
    from libs.feature_flagging.feature_flagging import (
        feature_flag_identities,
        get_tenant_feature_flag_config_for_identities,
    )

    # ``is not None`` on purpose: an enabled flag whose record carries no
    # ``config`` evaluates to an empty dict — falsy, but still "enabled".
    config = await get_tenant_feature_flag_config_for_identities(
        flag_key, feature_flag_identities(user), tenant
    )
    if config is not None:
        return

    logger.info("feature gate closed: %s disabled for tenant=%s", flag_key, tenant)
    raise HTTPException(status_code=404, detail=f"{label or 'This feature'} not found")


async def require_allowlist_feature_enabled(
    flag_key: str, tenant: str, user: User, *, label: Optional[str] = None
) -> None:
    """404 unless *flag_key* is a plain email/sub allowlist that lists this caller.

    The flag-only counterpart of :func:`require_feature_enabled`, for surfaces
    with no role or ACL-scope check in front of them. Same identities (sub and
    lowercased email, so access can be pre-seeded by email), same single DB read,
    same 404-not-403 — but evaluated by
    :func:`libs.feature_flagging.feature_flagging.evaluate_allowlist_flag_config_for_identities`,
    which fails closed on ``method="all"``, ``"excludes"`` and attribute
    conditions. A DB error also fails closed: this gate guards other people's
    conversations, so "could not check" must never read as "allowed".
    """
    from libs.database.tenant_settings_repository import get_tenant_setting_async
    from libs.feature_flagging.feature_flagging import (
        allowlist_identities,
        evaluate_allowlist_flag_config_for_identities,
    )

    config = None
    try:
        record = await get_tenant_setting_async(tenant, flag_key)
        config = evaluate_allowlist_flag_config_for_identities(
            record, allowlist_identities(user), tenant
        )
    except Exception:
        logger.exception("feature gate error: %s for tenant=%s", flag_key, tenant)

    # ``is not None``: an enabled flag with no ``config`` is an empty dict.
    if config is not None:
        return

    logger.info("feature gate closed: %s disabled for tenant=%s", flag_key, tenant)
    raise HTTPException(status_code=404, detail=f"{label or 'This feature'} not found")
