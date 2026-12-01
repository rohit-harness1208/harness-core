"""CrmCallLogPort — persistence seam for the CRM call log (S3 + crm_call_records).

The submit use-case depends on this to record what it sends and what the CRM
returns, WITHOUT knowing about S3 or SQL. All methods are best-effort by contract:
implementations must never raise into the caller — a logging failure can't block a
CRM submit.

The submit-path writes (``record_request`` / ``record_result`` /
``record_submitted``) may return ``False`` to report that the best-effort write
failed (already logged), so the caller can surface it; ``True`` or ``None`` means
no failure to report.

Copied from ``integrations/v2/domain/ports/crm_call_log.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from abc import ABC, abstractmethod
from typing import Any

from control_plane.features.call_logging.domain.models.call_log import CallLogEntry


class CrmCallLogPort(ABC):
    @abstractmethod
    async def record_request(self, entry: CallLogEntry) -> bool | None:
        """Phase 1: persist the outbound request (composite + transport payload) to
        S3 and upsert the session's row (status set, response pending)."""

    @abstractmethod
    async def record_result(
        self, entry: CallLogEntry, write_result: dict, client: Any = None
    ) -> bool | None:
        """Phase 2: persist the CRM response + detailed records to S3, append the
        attempt to metadata.json, and upsert the row with the response pointers,
        external_call_id, http_status and checksum. ``client`` (optional, the same
        CrmClientPort the write used) lets the implementation fetch each succeeded
        record's own live field values (via CrmClientPort.get_record) before
        logging it, instead of just the write acknowledgement."""

    @abstractmethod
    async def upsert_inbound(self, entry: CallLogEntry) -> None:
        """Upsert a synced (inbound) CRM call row."""

    async def record_submitted(self, entry: CallLogEntry) -> bool | None:
        """Flip the session's row to SUBMITTED after the two-step submit's second write
        succeeds. Non-abstract (best-effort, default no-op) so other impls needn't
        define it."""
        return None

    async def link_started_call(self, entry: CallLogEntry) -> None:
        """Record, up front, that this session was started FOR a known CRM call
        (the calendar's "Start Call" button, before the rep's ever said a word) —
        ``entry.external_call_id`` + ``entry.session_id`` are the pair that
        matters. Without this, a session started this way has no durable link
        back to that call until/unless the post-call extraction pipeline happens
        to re-derive the same id from the transcript, which it generally can't.
        Non-abstract (best-effort, default no-op) so other impls needn't define
        it."""
        return None
