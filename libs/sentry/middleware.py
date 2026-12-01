"""
FastAPI middleware integration for Sentry error tracking and request monitoring.
"""

import time
import uuid
from typing import Callable, Optional

import sentry_sdk
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from sentry_sdk import add_breadcrumb, set_context, set_tag
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from libs.logging.logging import (
    app_id_var,
    get_logger,
    request_id_var,
    session_id_var,
    user_id_var,
)
from libs.security.sensitive_headers import redact_headers

from .capture import capture_api_error

logger = get_logger(__name__)


class SentryMiddleware(BaseHTTPMiddleware):
    """
    Custom Sentry middleware for FastAPI applications.

    Provides:
    - Automatic error capturing for unhandled exceptions
    - Request/response context enrichment
    - Performance monitoring
    - Custom tags and breadcrumbs
    """

    def __init__(
        self,
        app: ASGIApp,
        excluded_paths: Optional[list] = None,
        capture_body: bool = False,
        max_body_size: int = 10000,
    ):
        """
        Initialize Sentry middleware.

        Args:
            app: ASGI application
            excluded_paths: List of paths to exclude from Sentry monitoring
            capture_body: Whether to capture request body (be careful with sensitive data)
            max_body_size: Maximum request body size to capture (bytes)
        """
        super().__init__(app)
        self.excluded_paths = excluded_paths or [
            "/health",
            "/",
            "/favicon.ico",
            "/docs",
            "/openapi.json",
        ]
        self.capture_body = capture_body
        self.max_body_size = max_body_size

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request through Sentry middleware."""
        request_path = request.scope["path"]

        # Skip excluded paths
        should_skip = False
        for path in self.excluded_paths:
            if path == "/" and request_path == "/":
                should_skip = True
                break
            elif path != "/" and request_path.startswith(path):
                should_skip = True
                break

        if should_skip:
            return await call_next(request)

        # Get request ID from logging context or generate new one
        request_id = request_id_var.get()
        if request_id == "-":
            request_id = str(uuid.uuid4())
            request_id_var.set(request_id)

        request.state.request_id = request_id

        # Start timing
        start_time = time.time()

        # Set up Sentry context
        with sentry_sdk.push_scope() as scope:
            await self._enrich_sentry_context(request, request_id, scope)

            try:
                # Process request
                response = await call_next(request)

                # Calculate duration
                duration = time.time() - start_time

                # Add success breadcrumb
                add_breadcrumb(
                    message="Request completed successfully",
                    category="http",
                    level="info",
                    data={
                        "method": request.method,
                        "url": str(request.url),
                        "status_code": response.status_code,
                        "duration_ms": round(duration * 1000, 2),
                        "request_id": request_id,
                    },
                )

                # Set response headers
                response.headers["X-Request-ID"] = request_id

                return response

            except Exception as exc:
                # Calculate duration
                duration = time.time() - start_time

                # Determine status code for the error. Some exceptions (HTTPError,
                # routing/permission errors) declare a ``status_code`` attribute that is
                # None (e.g. an outbound connection/timeout with no HTTP status), so
                # ``getattr(..., 500)`` would still return None — coerce it to 500 or the
                # JSONResponse below crashes in Starlette's init_headers (None < 200).
                status_code = getattr(exc, "status_code", None) or 500

                # Capture the error with API-specific context
                event_id = capture_api_error(
                    error=exc,
                    endpoint=request_path,
                    method=request.method,
                    status_code=status_code,
                    user_id=await self._extract_user_id(request),
                    request_id=request_id,
                    additional_context={
                        "duration_ms": round(duration * 1000, 2),
                        "query_params": dict(request.query_params),
                        "headers": redact_headers(request.headers),
                    },
                )

                # Log the error
                logger.error(
                    f"Unhandled exception in {request.method} {request_path}: {exc}",
                    extra={
                        "request_id": request_id,
                        "sentry_event_id": event_id,
                        "duration_ms": round(duration * 1000, 2),
                    },
                )

                # Return error response
                return JSONResponse(
                    status_code=status_code,
                    content={
                        "error": "Internal server error",
                        "request_id": request_id,
                        "sentry_event_id": (
                            event_id if logger.level == "DEBUG" else None
                        ),
                    },
                    headers={"X-Request-ID": request_id},
                )

    async def _enrich_sentry_context(
        self, request: Request, request_id: str, scope
    ) -> None:
        """Enrich Sentry scope with request context."""
        request_path = request.scope["path"]

        # Extract all context IDs from logging context variables
        session_id = session_id_var.get("-")
        user_id = user_id_var.get("-")
        app_id = app_id_var.get("-")

        # Set basic tags from request
        set_tag("request_id", request_id)
        set_tag("method", request.method)
        set_tag("endpoint", request_path)
        set_tag("user_agent", request.headers.get("user-agent", "unknown"))

        # Set context tags from logging context variables
        if session_id != "-":
            set_tag("session_id", session_id)
        if user_id != "-":
            set_tag("user_id", user_id)
            # Also set user context for Sentry's user tracking
            scope.set_user({"id": user_id})
        if app_id != "-":
            set_tag("app_id", app_id)

        # Fallback: try to extract user_id from request if not in context
        if user_id == "-":
            fallback_user_id = await self._extract_user_id(request)
            if fallback_user_id:
                scope.set_user({"id": fallback_user_id})
                set_tag("user_id", fallback_user_id)

        # Set request context
        request_context = {
            "url": str(request.url),
            "method": request.method,
            "headers": redact_headers(request.headers),
            "query_params": dict(request.query_params),
            "path_params": request.path_params,
            "request_id": request_id,
            # Include logging context IDs
            "session_id": session_id if session_id != "-" else None,
            "user_id": user_id if user_id != "-" else None,
            "app_id": app_id if app_id != "-" else None,
        }

        # Capture request body if enabled and appropriate
        if (
            self.capture_body
            and request.method in ["POST", "PUT", "PATCH"]
            and request.headers.get("content-type", "").startswith("application/json")
        ):
            try:
                content_length = int(request.headers.get("content-length", 0))
                if content_length <= self.max_body_size:
                    body = await self._get_request_body(request)
                    if body:
                        request_context["body"] = body
            except Exception as e:
                logger.debug(f"Failed to capture request body: {e}")

        set_context("request", request_context)

        # Add breadcrumb for request start
        breadcrumb_data = {
            "method": request.method,
            "url": str(request.url),
            "request_id": request_id,
        }

        # Add context IDs to breadcrumb if available
        if session_id != "-":
            breadcrumb_data["session_id"] = session_id
        if user_id != "-":
            breadcrumb_data["user_id"] = user_id
        if app_id != "-":
            breadcrumb_data["app_id"] = app_id

        add_breadcrumb(
            message=f"Request started: {request.method} {request_path}",
            category="http",
            level="info",
            data=breadcrumb_data,
        )

    async def _extract_user_id(self, request: Request) -> Optional[str]:
        """Extract user ID from request if available."""
        try:
            # Try to get from request state (set by auth middleware)
            if hasattr(request.state, "user_id"):
                return request.state.user_id

            return None
        except Exception as e:
            logger.debug(f"Failed to extract user ID: {e}")
            return None

    async def _get_request_body(self, request: Request) -> Optional[str]:
        """Safely get request body as string."""
        try:
            body = await request.body()
            if body:
                return body.decode("utf-8")[: self.max_body_size]
            return None
        except Exception as e:
            logger.debug(f"Failed to get request body: {e}")
            return None


class SentryTransactionMiddleware(BaseHTTPMiddleware):
    """
    Simplified Sentry transaction middleware for performance monitoring.
    Use this if you only want performance monitoring without custom error handling.
    """

    def __init__(self, app: ASGIApp, excluded_paths: Optional[list] = None):
        super().__init__(app)
        self.excluded_paths = excluded_paths or ["/health", "/", "/favicon.ico"]

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request with Sentry transaction tracking."""
        request_path = request.scope["path"]

        # Skip excluded paths
        should_skip = False
        for path in self.excluded_paths:
            if path == "/" and request_path == "/":
                should_skip = True
                break
            elif path != "/" and request_path.startswith(path):
                should_skip = True
                break

        if should_skip:
            return await call_next(request)

        # Create transaction
        transaction_name = f"{request.method} {request_path}"

        with sentry_sdk.start_transaction(
            op="http.server", name=transaction_name, source="route"
        ) as transaction:
            # Set transaction context
            transaction.set_tag("method", request.method)
            transaction.set_tag("endpoint", request_path)

            # Process request
            response = await call_next(request)

            # Set response context
            transaction.set_tag("status_code", response.status_code)
            transaction.set_context(
                "response",
                {
                    "status_code": response.status_code,
                    "headers": dict(response.headers),
                },
            )

            return response
