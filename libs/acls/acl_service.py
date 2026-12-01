import os
from typing import Dict, List, Optional, Union

import redis

from libs.commons.auth.cognito import User
from libs.commons.auth.sessions import Session
from libs.logging.logging import get_logger

logger = get_logger(__name__)
# app_access_roles_list = os.getenv("APP_ACCESS_LIST")  # eg: voiceai_dev_superuser

# app_access_email_list = os.getenv("APP_ACCESS_EMAIL_LIST")
PRODUCT_CODE = os.getenv("PRODUCT_CODE", "harness")


class AclService:
    def __init__(self):
        # self.valid_roles = [
        #     role.strip() for role in access_list.split(",") if role.strip()
        # ]
        # self.valid_emails = [
        #     email.strip() for email in app_access_email_list.split(",") if email.strip()
        # ]
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.redis = redis.from_url(redis_url, decode_responses=True)
        # logger.debug(f"ACL Service initialized with valid roles: {self.valid_roles}")

    # def is_role_present(self, role: str) -> bool:
    #     return role in self.valid_roles

    # def get_role_scopes(self, role: str) -> List[str]:
    #     # Give full access to all valid roles
    #     if role in self.valid_roles:
    #         return ["*"]
    #     return []

    def get_role_scopes(self, key: str, role: str) -> List[str]:
        """Get role scopes from Redis hash"""
        try:
            scopes_string = self.redis.hget(key, role)
            if not scopes_string:
                return []
            # Convert comma-separated string back to list
            return [
                scope.strip() for scope in scopes_string.split(",") if scope.strip()
            ]
        except Exception as e:
            logger.error(f"Error fetching role {role} from Redis: {e}", exc_info=True)
            return []

    def can_access(
        self,
        auth: Union[Session, User],
        scope: Union[str, Dict[str, str]],
        role_name: Optional[str] = None,
    ) -> bool:
        """
        Check if user has access to a specific scope.

        Note: app_access_status is checked by ACL middleware,
        this method only checks role-based scope permissions.

        Args:
            auth: User or Session object
            scope: Scope string or dict with 'key' field
            role_name: Optional role name override

        Returns:
            bool: True if user has access, False otherwise
        """
        user = auth.user if isinstance(auth, Session) else auth
        # Get user's role (or use override)
        role = role_name or user.role or "user"

        # Fetch allowed scopes for this role from Redis
        redis_key = f"{PRODUCT_CODE}:{user.tenant_id}:roles"

        allowed_scopes = self.get_role_scopes(redis_key, role)

        # Extract scope name
        scope_name = scope.lower() if isinstance(scope, str) else scope["key"].lower()

        # Check wildcard access
        if "*" in allowed_scopes:
            return True

        # Check specific scope
        has_access = scope_name.strip() in [s.lower().strip() for s in allowed_scopes]
        return has_access
