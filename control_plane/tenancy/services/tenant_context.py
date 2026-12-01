"""The process's ``TenantContext``, built from settings.

The tenant always comes from the deployment's settings (``TENANT_NAME``),
lowercased and with aliases resolved; a caller's token never chooses it. This
replaces two old readers that disagreed: one preferred ``TENANT_NAME`` and
lowercased, the other preferred the token's tenant and did not.

``get_tenant_context`` takes no arguments, so it works as a FastAPI
dependency (``Depends(get_tenant_context)``).
"""

from __future__ import annotations

from functools import cache

from libs.logging.logging import get_logger

from control_plane.config import Settings, get_settings
from control_plane.tenancy.domain.tenant_context import TenantContext, TenantMismatch
from control_plane.tenancy.services.client_config import find_client_config

logger = get_logger(__name__)


def build_tenant_context(settings: Settings) -> TenantContext:
    """The context for ``settings``; an unknown ``TENANT_NAME`` fails clearly."""
    config = find_client_config(settings.deployment.tenant_name)
    return TenantContext(
        name=config.name,
        environment=settings.deployment.environment,
        config=config,
    )


@cache
def get_tenant_context() -> TenantContext:
    """The process-wide context, built on first use from ``get_settings()``."""
    return build_tenant_context(get_settings())


def tenant_key() -> str:
    """The tenant tenant-scoped rows are read and written under.

    Replaces the old ``feature_flag_tenant_key`` and ``require_tenant``: it is
    the deployment's data tenant (``TenantContext.data_tenant``), so it is
    never empty. Pack, config and prompt lookups use ``TenantContext.name``.
    """
    return get_tenant_context().data_tenant


def ensure_token_tenant(
    token_tenant: str | None,
    *,
    reject: bool = False,
    context: TenantContext | None = None,
) -> None:
    """Check a caller's token tenant against the deployment's data tenant.

    The user's tenant comes from the ACL row of the data they sign in to, so
    it is compared with ``data_tenant`` (the client's name unless its config
    says otherwise). A missing or blank value, the data tenant or one of the
    client's aliases for it (any case) pass. Anything else is logged as a warning, and with ``reject=True``
    raises ``TenantMismatch``. Nothing compared the two before, so this only
    logs until the auth step has checked real token values.
    """
    if not (token_tenant or "").strip():
        return
    context = context or get_tenant_context()
    if context.is_data_tenant(token_tenant):
        return
    logger.warning(
        "token tenant %r does not match the deployment data tenant %r",
        token_tenant,
        context.data_tenant,
    )
    if reject:
        raise TenantMismatch(
            f"Token tenant {token_tenant!r} does not match {context.data_tenant!r}"
        )
