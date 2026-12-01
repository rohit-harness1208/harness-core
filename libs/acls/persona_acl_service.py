"""
Persona ACL Service for processors.

Queries PostgreSQL (users table) for persona-based user lookups.
Used by processors that do not import from the authentication module.
"""

from typing import List

from libs.database.user_repository import (
    get_users_by_persona,
    get_users_by_persona_async,
)
from libs.logging.logging import get_logger

logger = get_logger(__name__)


class PersonaAclService:
    """
    Service for querying users by persona (e.g. TAM) within a tenant.
    Reads from PostgreSQL users table via user_repository.
    """

    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        PersonaAclService._initialized = True

    async def get_users_by_persona(
        self, tenant_id: str, persona: str, status: str = "active"
    ) -> List[dict]:
        """
        Get all users with a specific persona within a tenant (async).

        Args:
            tenant_id: Tenant identifier
            persona: Persona type (e.g., "tam", "hcp")
            status: Filter by status (default: "active")

        Returns:
            List of user dicts with provider_user_id, email_id, role, status, tenant_id, persona
        """
        try:
            logger.debug(
                f"Querying users with persona '{persona}' in tenant '{tenant_id}'"
            )
            items = await get_users_by_persona_async(tenant_id, persona, status)
            logger.info(
                f"Found {len(items)} users with persona '{persona}' in tenant '{tenant_id}'"
            )
            return items
        except Exception as e:
            logger.error(
                f"Error fetching users with persona '{persona}' in tenant '{tenant_id}': "
                f"{type(e).__name__}: {str(e)}",
                exc_info=True,
            )
            return []

    async def get_provider_user_ids_by_persona(
        self, tenant_id: str, persona: str, status: str = "active"
    ) -> List[str]:
        """
        Get list of provider_user_ids for users with a specific persona (async).
        """
        items = await self.get_users_by_persona(tenant_id, persona, status)
        return [
            item.get("provider_user_id")
            for item in items
            if item.get("provider_user_id")
        ]

    # ---- Sync variants (for processors / scripts that have no event loop) ----

    def get_users_by_persona_sync(
        self, tenant_id: str, persona: str, status: str = "active"
    ) -> List[dict]:
        """Sync version of get_users_by_persona. Safe to call from non-async code."""
        try:
            logger.debug(
                f"Querying users with persona '{persona}' in tenant '{tenant_id}'"
            )
            items = get_users_by_persona(tenant_id, persona, status)
            logger.info(
                f"Found {len(items)} users with persona '{persona}' in tenant '{tenant_id}'"
            )
            return items
        except Exception as e:
            logger.error(
                f"Error fetching users with persona '{persona}' in tenant '{tenant_id}': "
                f"{type(e).__name__}: {str(e)}",
                exc_info=True,
            )
            return []

    def get_provider_user_ids_by_persona_sync(
        self, tenant_id: str, persona: str, status: str = "active"
    ) -> List[str]:
        """Sync version of get_provider_user_ids_by_persona."""
        items = self.get_users_by_persona_sync(tenant_id, persona, status)
        return [
            item.get("provider_user_id")
            for item in items
            if item.get("provider_user_id")
        ]


persona_acl_service = PersonaAclService()
