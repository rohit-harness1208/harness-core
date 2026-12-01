from typing import List

from fastapi import HTTPException

from libs.database.alerts_settings_repository import (
    get_alert_source_configuration as _get_config,
)
from libs.database.sync_session import SyncSessionLocal
from libs.logging.logging import get_logger

logger = get_logger(__name__)


def get_alert_source_configuration(
    tenant_name: str, setting_key: str, required_fields: List[str]
) -> dict:
    """Fetch and validate an alert-source configuration from tenant_settings.

    Mirrors crm_config.py::get_crm_configuration() — same storage
    pattern (TenantSetting), same 404/400/500 HTTPException shape.
    """
    db = SyncSessionLocal()
    try:
        try:
            return _get_config(db, tenant_name, setting_key, required_fields)
        except ValueError as e:
            message = str(e)
            status_code = 404 if "No active" in message else 400
            raise HTTPException(status_code=status_code, detail=message)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Error fetching alert-source configuration for tenant %s: %s",
            tenant_name,
            e,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch alert-source configuration: {e}",
        )
    finally:
        db.close()
