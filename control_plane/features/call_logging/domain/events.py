"""Events the call logging feature announces."""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Self

from control_plane.events import Event

FEATURE_EXTRACTION_ONLY = "feature_extraction_only"


@dataclasses.dataclass(frozen=True)
class PostCallSubmitted(Event):
    """A post-call note was submitted (or its summary saved without CRM v2).

    Travels on the VAPI end-of-call queue in the message format both old
    senders use (``session_update_service._maybe_trigger_feature_extraction``
    and ``post_submit_crm_workflow._trigger_feature_extraction``). That queue
    also carries VAPI end-of-call reports, so ``matches`` checks
    ``message_type``.
    """

    name: ClassVar[str] = "post_call_submitted"
    queue: ClassVar[str | None] = "end_of_call"

    session_id: str
    tenant_id: str | None = None

    def to_message(self) -> dict[str, Any]:
        return {
            "message_type": FEATURE_EXTRACTION_ONLY,
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
        }

    @classmethod
    def matches(cls, body: dict[str, Any]) -> bool:
        return body.get("message_type") == FEATURE_EXTRACTION_ONLY

    @classmethod
    def from_message(cls, body: dict[str, Any]) -> Self:
        return cls(
            # The old consumer reads a missing session id as "unknown".
            session_id=body.get("session_id", "unknown"),
            tenant_id=body.get("tenant_id"),
        )
