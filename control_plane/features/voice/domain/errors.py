"""Errors the voice services raise for the routes to answer with."""

from __future__ import annotations


class VoiceRequestError(Exception):
    """A refused or failed voice request, with the HTTP status and detail the
    old services raised as ``fastapi.HTTPException`` (services may not import
    fastapi; the routes turn this back into the same ``HTTPException``)."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


__all__ = ["VoiceRequestError"]
