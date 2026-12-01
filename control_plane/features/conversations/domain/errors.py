"""Errors the conversations services raise for the routes to answer with."""

from __future__ import annotations


class SessionSearchError(Exception):
    """A session-search failure with the HTTP status and detail the old service
    raised as ``fastapi.HTTPException`` (services may not import fastapi; the
    route turns this back into the same ``HTTPException``)."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class WorkflowRequestError(Exception):
    """A refused or invalid workflow request, with the HTTP status and detail the
    old services raised as ``fastapi.HTTPException`` (services may not import
    fastapi; the routes turn this back into the same ``HTTPException``).

    Moved here from the old orchestration feature (its chat-turn services now
    live in this feature)."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


__all__ = ["SessionSearchError", "WorkflowRequestError"]
