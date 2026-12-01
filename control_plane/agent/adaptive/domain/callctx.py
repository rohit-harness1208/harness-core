"""The id of the tool call being run, for code that has no argument for it.

``AdaptiveTool.run`` sets it before the invoker runs the tool, so everything
the call causes (the broker's audit records, write outcomes, the idempotency
key) carries the same ``call_id`` as the ``tool_call`` event. A ``ContextVar``
keeps concurrent calls apart.
"""

from __future__ import annotations

from contextvars import ContextVar

CURRENT_CALL_ID: ContextVar[str] = ContextVar("adaptive_call_id", default="")

__all__ = ["CURRENT_CALL_ID"]
