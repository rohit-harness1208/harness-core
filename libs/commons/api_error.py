"""An API error with a machine-readable code, rendered in the house envelope.

``ResponseTransformerMiddleware`` passes through any body that already has
``code`` and ``success`` (see ``libs.commons.response_transformer``), so these
responses keep ``error.code`` (``stale_update``, ``access_password_invalid``,
…) for clients to branch on, instead of the transformer's generic
``{"detail": …}``. Same envelope as ``partner_api`` errors.

Raise it (or a subclass) anywhere in a request; :func:`api_error_handler`,
registered once in ``app.py``, renders it.
"""

from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str, **extra: Any):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.extra = extra

    def to_response(self) -> JSONResponse:
        return JSONResponse(
            status_code=self.status_code,
            content={
                "code": self.status_code,
                "success": False,
                "message": self.message,
                "error": {"code": self.code, "message": self.message, **self.extra},
            },
        )


async def api_error_handler(request, exc: ApiError) -> JSONResponse:
    return exc.to_response()
