"""
Request logging middleware using pure ASGI interface.

Copied from ``libs.logging.request_logging_middleware``; the session is read
through auth's ``AuthenticationService`` instead of the old
``libs.commons.auth.dependencies.get_session`` (same cookie, same lookup).

Uses pure ASGI instead of BaseHTTPMiddleware to avoid event-loop deadlocks
caused by stacking multiple BaseHTTPMiddleware instances with synchronous
blocking calls.
"""

import json
import time
import uuid
from typing import List, Optional

from fastapi import Request
from libs.logging.logging import SessionContextManager, get_logger
from starlette.types import ASGIApp, Receive, Scope, Send

from control_plane.auth.dependencies import get_authentication_service
from control_plane.auth.domain.cookies import COOKIE_NAME

logger = get_logger("request")


class RequestLoggingMiddleware:
    """Middleware for logging requests and responses with session context."""

    def __init__(self, app: ASGIApp, skip_paths: List[str] = None):
        self.app = app
        self.skip_paths = skip_paths or []

    def _extract_session_id_from_path(self, path: str) -> Optional[str]:
        """Extract chat session ID from request URL path."""
        try:
            path_parts = path.split("/")

            # Pattern: /api/session/{session_id}
            if len(path_parts) >= 4:
                if (
                    path_parts[1] == "api"
                    and path_parts[2] == "session"
                    and len(path_parts[3]) > 0
                ):
                    return path_parts[3]

                # Pattern: /api/workflow/stream/{session_id}
                elif (
                    path_parts[1] == "api"
                    and path_parts[2] == "workflow"
                    and path_parts[3] == "stream"
                    and len(path_parts) > 4
                    and len(path_parts[4]) > 0
                ):
                    return path_parts[4]
        except Exception as e:
            logger.error(f"Error extracting session ID: {e}")
        return None

    async def _extract_session_id_from_body(
        self, receive: Receive
    ) -> tuple[Optional[str], Receive]:
        """
        Read the request body to extract session_id, then return a replay
        receive callable so downstream handlers can read the body again.

        Returns:
            (session_id_or_None, replay_receive_callable)
        """
        messages = []
        while True:
            message = await receive()
            messages.append(message)
            if message.get("type") == "http.request":
                if not message.get("more_body", False):
                    break
            elif message.get("type") == "http.disconnect":
                break

        body = b"".join(
            m.get("body", b"") for m in messages if m.get("type") == "http.request"
        )

        session_id = None
        if body:
            try:
                body_data = json.loads(body.decode("utf-8"))
                if isinstance(body_data, dict):
                    candidate = body_data.get("session_id")
                    if isinstance(candidate, str):
                        session_id = candidate
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass

        buffered = list(messages)

        async def replay_receive():
            if buffered:
                return buffered.pop(0)
            return await receive()

        return session_id, replay_receive

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        path = scope["path"]

        if path in self.skip_paths:
            await self.app(scope, receive, send)
            return

        request_id = str(uuid.uuid4())

        # The session cookie only (no bearer), as the old get_session read it.
        auth_session = await get_authentication_service().get_session(
            request.cookies.get(COOKIE_NAME)
        )
        auth_session_id = auth_session.session_id if auth_session else None
        user_id = auth_session.user.sub if auth_session else None

        app_session_id = self._extract_session_id_from_path(path)

        active_receive = receive
        if request.method == "POST" and not app_session_id:
            try:
                (
                    app_session_id,
                    active_receive,
                ) = await self._extract_session_id_from_body(receive)
            except Exception as e:
                logger.error(f"Error extracting session ID from body: {e}")

        start_time = time.time()
        status_code = None

        async def send_wrapper(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        with SessionContextManager(
            user_id=user_id,
            request_id=request_id,
            auth_id=auth_session_id,
            app_id=app_session_id,
        ):
            logger.info(
                f"Request started: {request.method} {path} "
                f"query={dict(request.query_params)} "
                f"client_ip={request.client.host if request.client else 'unknown'}"
            )

            try:
                await self.app(scope, active_receive, send_wrapper)

                duration = round((time.time() - start_time) * 1000, 2)

                logger.info(
                    f"Request completed: {request.method} {path} "
                    f"status={status_code} duration={duration}ms"
                )

            except Exception as e:
                duration = round((time.time() - start_time) * 1000, 2)

                logger.error(
                    f"Request failed: {request.method} {path} "
                    f"error={str(e)} duration={duration}ms",
                    exc_info=True,
                )

                raise
