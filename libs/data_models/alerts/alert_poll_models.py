"""Data shapes for the Alerts live-read pipeline."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class NormalizedAlert(BaseModel):
    """Output of an AlertSourceProvider.normalize() call — the canonical
    shape a live read filters/displays directly (no DB row in between)."""

    external_ref: str
    rep_email: Optional[str] = None
    external_rep_id: Optional[str] = None
    title: Optional[str] = None
    body: Optional[str] = None
    alert_type: Optional[str] = None
    entity_type: Optional[str] = None
    session_ids: List[str] = []
    attributes: Dict[str, Any] = {}
    raw_payload: Dict[str, Any] = {}
    account_id: Optional[int] = None
    account_name: Optional[str] = None
    hcp_name: Optional[str] = None
    expiry_date: Optional[datetime] = None
    reason_for_alert: Optional[str] = None
    source_created_at: Optional[datetime] = None
    call_timestamp: Optional[datetime] = None
    """When the underlying call that generated this alert happened —
    distinct from source_created_at (when AIDA generated the alert
    record). No timezone suffix on the wire (unlike created_timestamp), so
    this is parsed as a naive datetime."""
    source_status: Optional[str] = None
    """Source system's own status for this record (e.g. J&J's
    pending/approved/declined/sent_to_crm) — mapped to Harness' display
    vocabulary in alerts.services.alert_service."""


class PollPageResult(BaseModel):
    """One page of raw records from an AlertSourceProvider.poll_page() call."""

    raw_records: List[Dict[str, Any]]
    current_page: int
    total_pages: int
    max_source_created_at: Optional[datetime] = None
