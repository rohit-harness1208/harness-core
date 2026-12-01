"""Refusals the field-insights services raise.

The old services and the shared ``_resolve_provider_user_id`` raised FastAPI's
``HTTPException``. Services may not use the web framework, so they raise
``RequestRejected`` with the same status and detail, and the routes turn it
back into the identical ``HTTPException`` at the call site (see
``api/routes/field_insights/_shared.py``). ``str()`` matches
``HTTPException``'s, so anything that logs the error logs the same text.
"""

from __future__ import annotations


class RequestRejected(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail

    def __str__(self) -> str:
        return f"{self.status_code}: {self.detail}"

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}"
            f"(status_code={self.status_code!r}, detail={self.detail!r})"
        )
