"""
Repository for marketplace integrations stored in tenant_settings table.
Replaces DynamoDB marketplace table access with PostgreSQL.
"""

from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from libs.database.sync_models import TenantSetting
from libs.logging.logging import get_logger

logger = get_logger(__name__)


class MarketplaceRepository:
    """Repository for accessing marketplace integrations from PostgreSQL."""

    SETTING_KEY = "crm_crm_integration"

    @staticmethod
    def get_crm_integration(
        db: Session,
        tenant_name: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Fetch Crm CRM integration configuration for a tenant.

        Args:
            db: SQLAlchemy session
            tenant_name: Tenant name (e.g. '<tenant>')

        Returns:
            Integration configuration dict or None if not found

        Example response:
            {
                "id": "a185826b-744a-4954-ba40-f34ddbdf50f7",
                "name": "CRM CRM Integration",
                "status": "active",
                "configuration": {
                    "apiBaseUrl": "https://<tenant>-crm--uat.sandbox.my.salesforce.com",
                    "clientID": "...",
                    "clientSecret": "...",
                    "username": "...",
                    "password": "..."
                }
            }
        """
        try:
            setting = (
                db.query(TenantSetting)
                .filter(
                    TenantSetting.tenant_name == tenant_name,
                    TenantSetting.setting_key == MarketplaceRepository.SETTING_KEY,
                )
                .first()
            )

            if not setting:
                logger.warning(f"No Crm integration found for tenant '{tenant_name}'")
                return None

            # Return the entire setting_value which contains the integration config
            return setting.setting_value

        except Exception as e:
            logger.error(
                f"Error fetching Crm integration for tenant '{tenant_name}': {e}"
            )
            return None

    @staticmethod
    def get_active_crm_integration(
        db: Session,
        tenant_name: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Fetch active Crm CRM integration configuration for a tenant.

        Args:
            db: SQLAlchemy session
            tenant_name: Tenant name (e.g. '<tenant>')

        Returns:
            Integration configuration dict or None if not found or inactive
        """
        integration = MarketplaceRepository.get_crm_integration(
            db,
            tenant_name,
        )

        if not integration:
            return None

        # Check if integration is active
        if integration.get("status") != "active":
            logger.warning(
                f"Crm integration for tenant '{tenant_name}' is not active "
                f"(status: {integration.get('status')})"
            )
            return None

        return integration

    @staticmethod
    def get_crm_credentials(
        db: Session,
        tenant_name: str,
    ) -> Optional[Dict[str, str]]:
        """
        Fetch Crm CRM credentials (configuration only) for a tenant.

        Args:
            db: SQLAlchemy session
            tenant_name: Tenant name (e.g. '<tenant>')

        Returns:
            Credentials dict with apiBaseUrl, clientID, clientSecret, username, password
            or None if not found or inactive

        Example response:
            {
                "apiBaseUrl": "https://<tenant>-crm--uat.sandbox.my.salesforce.com",
                "clientID": "...",
                "clientSecret": "...",
                "username": "...",
                "password": "..."
            }
        """
        integration = MarketplaceRepository.get_active_crm_integration(
            db,
            tenant_name,
        )

        if not integration:
            return None

        return integration.get("configuration")
