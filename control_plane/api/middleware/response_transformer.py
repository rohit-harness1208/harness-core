import json
from typing import Any, Dict, List, Optional

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware


class ResponseTransformerMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, excluded_paths: Optional[List[str]] = None):
        super().__init__(app)
        self.excluded_paths = excluded_paths or []

    def _should_exclude_path(self, path: str) -> bool:
        """Check if the path should be excluded from transformation"""
        for excluded_path in self.excluded_paths:
            if path.startswith(excluded_path):
                return True
        return False

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)

        # Skip transformation for excluded paths
        if self._should_exclude_path(request.scope["path"]):
            return response

        content_type = response.headers.get("content-type", "")

        # Only transform JSON responses with 2xx, 4xx, or 5xx status codes
        if 200 <= response.status_code < 600 and content_type.startswith(
            "application/json"
        ):
            # Read the original body
            body = b""
            async for chunk in response.body_iterator:
                body += chunk

            def _clone_raw_response(body_bytes: bytes) -> Response:
                """Return the original response with the original body and headers."""
                cloned = Response(
                    content=body_bytes,
                    status_code=response.status_code,
                    media_type=response.media_type,
                )
                # copy all headers including cookies
                for name, value in response.headers.items():
                    cloned.headers[name] = value
                return cloned

            try:
                data = json.loads(body.decode())
            except Exception:
                # If transformation fails, return original response (but we must rebuild it)
                return _clone_raw_response(body)

            # Skip transformation if already transformed (has 'code' and 'success' fields)
            if isinstance(data, dict) and "code" in data and "success" in data:
                return _clone_raw_response(body)

            # Transform data
            transformed_data = transform_response(data, response.status_code)

            # Build new JSONResponse with transformed data
            new_response = JSONResponse(
                content=transformed_data,
                status_code=response.status_code,
            )

            # Copy over headers except content-type and content-length
            # (JSONResponse sets its own)
            for name, value in response.headers.items():
                lname = name.lower()
                if lname in ("content-type", "content-length", "set-cookie"):
                    continue
                new_response.headers[name] = value

            # Explicitly preserve ALL Set-Cookie headers
            for name, value in response.raw_headers:
                if name.lower() == b"set-cookie":
                    # append to new response headers
                    new_response.headers.append("set-cookie", value.decode("latin-1"))

            return new_response

        # Non-JSON responses: just pass through
        return response


def transform_response(
    data: Any, status_code: int = 200, extra: Optional[Dict] = None
) -> Dict[str, Any]:
    """Transform response data into standardized format"""

    # Determine success based on status code
    success = 200 <= status_code < 400

    # Handle error responses (4xx and 5xx)
    if not success:
        # For error responses, extract error message if it's in FastAPI format
        if isinstance(data, dict) and "detail" in data:
            error_message = data["detail"]
        elif isinstance(data, str):
            error_message = data
        else:
            error_message = "An error occurred"

        response = {
            "code": status_code,
            "success": False,
            "message": error_message,
            "error": data if isinstance(data, dict) else {"detail": error_message},
        }
    else:
        # Build response structure for successful responses
        if isinstance(data, list):
            # For arrays, wrap in data field and add count
            response = {
                "code": status_code,
                "success": success,
                "message": {"data": data},
                "count": len(data),
            }
        else:
            # For objects, use data directly
            response = {"code": status_code, "success": success, "message": data}

    # Add extra data for pagination or other purposes
    if extra:
        response.update(extra)

    return response


class StandardResponse:
    """Helper class for creating standardized responses"""

    @staticmethod
    def success(
        data: Any = None, code: int = 200, extra: Optional[Dict] = None
    ) -> Dict[str, Any]:
        return transform_response(data, code, extra)

    @staticmethod
    def error(
        message: str, code: int = 400, extra: Optional[Dict] = None
    ) -> Dict[str, Any]:
        return transform_response(message, code, extra)

    @staticmethod
    def paginated(
        data: List,
        total: int,
        page: int = 1,
        limit: int = 10,
        code: int = 200,
        tabs: Optional[List] = None,
        filters: Optional[List] = None,
    ) -> Dict[str, Any]:
        extra = {
            "pagination": {
                "total": total,
                "page": page,
                "limit": limit,
                "pages": (total + limit - 1) // limit,
            }
        }
        response = {
            "code": code,
            "success": 200 <= code < 400,
            "message": {"data": data},
            "count": len(data),
        }
        response.update(extra)
        # Additive: config-driven list-view tabs. Omitted when the tenant has none,
        # so existing clients are unaffected.
        if tabs is not None:
            response["tabs"] = tabs
        # Additive sibling of `tabs`: config-driven list-view filter descriptors.
        # Omitted when the tenant has none, so existing clients are unaffected.
        if filters is not None:
            response["filters"] = filters
        return response
