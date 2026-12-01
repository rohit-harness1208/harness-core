"""Repository for an external alert-source integration's config, stored in
tenant_settings — same storage pattern Crm CRM uses (see
marketplace_repository.py), not a new env-var or vault-based scheme.

Which setting_key/required_fields a tenant's integration uses is a
business-layer decision, not a repo-wide constant — callers resolve those
from the tenant's own config (see tenant_configs/<tenant>/alerts.py) and
pass them in.

Plaintext-in-DB, same as Crm. That's an existing, repo-wide limitation
for third-party credentials, not something introduced here.
"""

from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from libs.database.sync_models import TenantSetting
from libs.logging.logging import get_logger

logger = get_logger(__name__)


class AlertSourceNotConfiguredError(ValueError):
    """Raised when a tenant has no integration row at all yet — an expected
    state during onboarding, distinct from a row that exists but is
    incomplete (which stays a plain ValueError, a real misconfiguration)."""


def get_alert_source_integration(
    db: Session, tenant_name: str, setting_key: str
) -> Optional[Dict[str, Any]]:
    """Fetch the raw alert-source integration config for a tenant, or None
    if unset."""
    setting = (
        db.query(TenantSetting)
        .filter(
            TenantSetting.tenant_name == tenant_name,
            TenantSetting.setting_key == setting_key,
        )
        .first()
    )
    if not setting:
        logger.warning(
            "No '%s' integration configured for tenant '%s'",
            setting_key,
            tenant_name,
        )
        return None
    return setting.setting_value


def get_alert_source_configuration(
    db: Session,
    tenant_name: str,
    setting_key: str,
    required_fields: List[str],
) -> Dict[str, Any]:
    """Fetch and validate an alert-source config. Raises ValueError if
    missing/incomplete (mirrors get_crm_configuration()'s validation, but
    this layer stays framework-agnostic — callers in a FastAPI context
    translate ValueError to an HTTPException)."""
    integration = get_alert_source_integration(db, tenant_name, setting_key)
    if not integration:
        raise AlertSourceNotConfiguredError(
            f"No active '{setting_key}' integration found for tenant: {tenant_name}"
        )

    missing = [f for f in required_fields if not integration.get(f)]
    if missing:
        raise ValueError(
            f"Missing required '{setting_key}' configuration field(s): {missing}"
        )

    return integration
