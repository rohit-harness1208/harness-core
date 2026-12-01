"""
Simplified ACL Middleware for baseline authentication and app access status checks.

This middleware provides the first layer of security by:
1. Ensuring users are authenticated (have valid session)
2. Checking user app_access_status is "active" or "invited"
3. Verifying user's role has "auth.login" scope (basic permission check)

For granular permission checks, use the @PermissionManager decorator on specific routes.

Uses pure ASGI interface instead of BaseHTTPMiddleware to avoid event-loop
deadlocks caused by stacking multiple BaseHTTPMiddleware instances with
synchronous blocking calls.
"""

import os
from typing import List, Optional

import redis.asyncio as aioredis
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from libs.commons.auth.dependencies import get_optional_user
from libs.logging.logging import get_logger

logger = get_logger(__name__)

PRODUCT_CODE = os.getenv("PRODUCT_CODE", "harness")


class ACLMiddleware:
    """
    Baseline authentication middleware that protects all routes by default.

    Routes are protected unless explicitly excluded.
    Use @PermissionManager decorator for granular scope-based permissions.
    """

    def __init__(self, app: ASGIApp, excluded_paths: Optional[List[str]] = None):
        self.app = app
        self.excluded_paths = excluded_paths or []

        self.default_excluded_paths = [
            "/",
            "/health",
            "/favicon.ico",
            "/docs",
            "/redoc",
            "/openapi.json",
        ]

        self.all_excluded_paths = self.default_excluded_paths + self.excluded_paths

        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.redis = aioredis.from_url(
            redis_url, decode_responses=True, socket_timeout=2, socket_connect_timeout=2
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        path = scope["path"]

        if self._is_path_excluded(path):
            await self.app(scope, receive, send)
            return

        try:
            # Get authenticated user (returns None if not authenticated)
            user = await get_optional_user(request)

            if not user:
                logger.warning(f"Unauthenticated request to protected path: {path}")
                response = JSONResponse(
                    status_code=401,
                    content={"detail": "Authentication required"},
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await response(scope, receive, send)
                return

            allowed_app_access_status = ["active", "invited"]
            user_app_status = getattr(user, "app_access_status", None)

            if user_app_status not in allowed_app_access_status:
                logger.warning(
                    f"Access denied for user {getattr(user, 'email', 'unknown')} "
                    f"with app_access_status: {user_app_status}"
                )
                response = JSONResponse(
                    status_code=403,
                    content={
                        "detail": f"Access denied: Please reach out to admins for access. "
                        f"Your current access status is: {user_app_status or 'unclaimed'}"
                    },
                )
                await response(scope, receive, send)
                return

            user_role = getattr(user, "role", None)
            user_tenant_id = getattr(user, "tenant_id", None)

            if not user_role or not user_tenant_id:
                logger.warning(
                    f"User {getattr(user, 'email', 'unknown')} missing role or tenant_id"
                )
                response = JSONResponse(
                    status_code=403,
                    content={
                        "detail": "Access denied: User role or tenant information is missing"
                    },
                )
                await response(scope, receive, send)
                return

            role_scopes = await self._get_role_scopes(user_tenant_id, user_role)

            if "*" not in role_scopes and "auth.login" not in role_scopes:
                logger.warning(
                    f"Access denied for user {getattr(user, 'email', 'unknown')} "
                    f"with role {user_role} - missing 'auth.login' scope"
                )
                response = JSONResponse(
                    status_code=403,
                    content={
                        "detail": "Access denied: Your role does not have permission to access this application. "
                        "Please contact your administrator."
                    },
                )
                await response(scope, receive, send)
                return

            await self.app(scope, receive, send)

        except Exception as e:
            logger.error(f"Error in ACL middleware: {e}", exc_info=True)
            response = JSONResponse(
                status_code=500, content={"detail": "Internal server error"}
            )
            await response(scope, receive, send)

    async def _get_role_scopes(self, tenant_id: str, role: str) -> List[str]:
        """
        Get role scopes from Redis cache.

        Args:
            tenant_id: The tenant ID
            role: The role name

        Returns:
            List of scope strings for this role
        """
        try:
            redis_key = f"{PRODUCT_CODE}:{tenant_id}:roles"
            scopes_string = await self.redis.hget(redis_key, role)

            if not scopes_string:
                logger.warning(
                    f"No scopes found in Redis for role '{role}' in tenant '{tenant_id}'"
                )
                return []

            scopes = [
                scope.strip() for scope in scopes_string.split(",") if scope.strip()
            ]
            return scopes

        except Exception as e:
            logger.error(
                f"Error fetching role scopes from Redis for role '{role}': {e}",
                exc_info=True,
            )
            return []

    def _is_path_excluded(self, path: str) -> bool:
        """
        Check if path should be excluded from ACL checks.

        Supports:
        - Exact matches: "/health" matches "/health"
        - Prefix matches: "/api/auth" matches "/api/auth/login"

        Takes the ASGI scope path, which carries neither a query string nor a
        fragment, so a literal "?" or "#" here is a decoded %3F/%23 and must be
        treated as an ordinary path character rather than a delimiter.
        """
        for excluded_path in self.all_excluded_paths:
            if excluded_path == "/" and path == "/":
                return True

            elif excluded_path != "/":
                if path == excluded_path:
                    return True
                if path.startswith(excluded_path + "/"):
                    return True

        return False
