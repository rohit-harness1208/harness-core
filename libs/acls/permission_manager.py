from functools import wraps
from typing import Callable, Dict, Union

from fastapi import HTTPException, Request

from libs.commons.auth.dependencies import get_optional_user, get_required_user
from libs.logging.logging import get_logger

from .acl_service import AclService
from .scopes_store import SCOPE_STORES

logger = get_logger(__name__)


class PermissionManager:
    """
    Decorator class for FastAPI route permission management

    Usage:
        @router.post("/tenants")
        @PermissionManager(scope="create", scope_store="TENANT")
        async def create_tenant():
            pass

        # Or with custom error messages
        @router.post("/tenants")
        @PermissionManager(
            scope="create",
            scope_store="TENANT",
            error_message="You don't have permission to create tenants",
            status_code=403
        )
        async def create_tenant():
            pass
    """

    def __init__(
        self,
        scope: str,
        scope_store: str,
        error_message: str = None,
        status_code: int = 403,
        optional: bool = False,
    ):
        """
        Initialize PermissionManager decorator

        Args:
            scope: The scope name to check (e.g., "create")
            scope_store: Which scope store to use ("ADMIN", "TENANT", "WORKFLOW", etc.)
            error_message: Custom error message for permission denied
            status_code: HTTP status code for permission denied (default: 403)
            optional: If True, allows unauthenticated users (returns None for user)
        """
        self.scope = scope
        self.scope_store = scope_store
        self.error_message = (
            error_message or f"Insufficient permissions for scope: {scope}"
        )
        self.status_code = status_code
        self.optional = optional
        self.acl_service = AclService()

        # Get the scope definition from the store
        self.scope_definition = self._get_scope_definition()

    def _get_scope_definition(self) -> Union[Dict[str, str], None]:
        """Get scope definition from the scope store"""
        store = SCOPE_STORES.get(self.scope_store)
        if not store:
            raise ValueError(f"Scope store '{self.scope_store}' not found")

        scope_def = store.get(self.scope)
        if not scope_def:
            raise ValueError(
                f"Scope '{self.scope}' not found in store '{self.scope_store}'"
            )

        return scope_def

    def __call__(self, func: Callable) -> Callable:
        """
        Decorator implementation
        """

        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Get the request object to extract user
            request = None
            user = None

            # Try to find request in args/kwargs
            for arg in args:
                if isinstance(arg, Request):
                    request = arg
                    break

            if not request:
                for key, value in kwargs.items():
                    if isinstance(value, Request):
                        request = value
                        break

            # Get user from request
            if request:
                try:
                    if self.optional:
                        user = await get_optional_user(request)
                    else:
                        user = await get_required_user(request)
                except HTTPException:
                    if not self.optional:
                        raise HTTPException(
                            status_code=401, detail="Authentication required"
                        )
                    user = None

            # Check permissions if user exists or if not optional
            if user or not self.optional:
                if not user:
                    raise HTTPException(
                        status_code=401, detail="Authentication required"
                    )

                # Check if user has required scope
                has_permission = self.acl_service.can_access(
                    user, self.scope_definition
                )

                if not has_permission:
                    logger.warning(
                        f"Permission denied for user {getattr(user, 'email', 'unknown')} "
                        f"on scope {self.scope_definition.get('key')}"
                    )
                    raise HTTPException(
                        status_code=self.status_code, detail=self.error_message
                    )

            # Call the original function
            return await func(*args, **kwargs)

        return wrapper


# Create a global ACL service instance for manual checks
acl_service = AclService()
