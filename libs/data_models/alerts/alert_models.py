"""Pydantic response models for the (read-only) Alerts feature.

The enum lives here at the pydantic layer only, mirroring the
notification_table_models.py pattern — there is no underlying DB column
anymore (every alert is a live read, not a stored row).
"""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class AlertStatus(str, Enum):
    """Harness' display vocabulary, mapped from AIDA's own status field
    (see alerts.services.alert_service._SOURCE_STATUS_MAP). No SYNC_FAILED
    anymore — that was a decision-dispatch-only outcome, and decisions no
    longer exist."""

    PENDING = "pending"
    APPROVED = "approved"
    DECLINED = "declined"
    SYNCED = "synced"


class AlertResponse(BaseModel):
    """One alert, as returned by the list endpoint and embedded in the
    session-history join. Sourced live from the tenant's alert source on
    every request — nothing here is read from local storage."""

    alert_id: str
    status: str
    title: Optional[str] = None
    body: Optional[str] = None
    alert_type: Optional[str] = None
    entity_type: Optional[str] = None
    brand: Optional[str] = None
    persona: Optional[str] = None
    account_id: Optional[int] = None
    account_name: Optional[str] = None
    hcp_name: Optional[str] = None
    expiry_date: Optional[str] = None
    reason_for_alert: Optional[str] = None
    session_ids: List[str] = []
    created_at: Optional[str] = None
    call_timestamp: Optional[str] = None
    # Captured in attributes at normalization — the FE detail panel's
    # Territory/Division meta rows were built for these.
    territories: Optional[List[str]] = None
    selling_division: Optional[List[str]] = None
    # The alert's assigned rep — mainly for a future cross-rep/admin view;
    # today's list endpoint always scopes to the caller's own alerts, so
    # this is redundant there but harmless, and the FE already renders it.
    rep_id: Optional[str] = None
    rep_name: Optional[str] = None

    model_config = ConfigDict(use_enum_values=True)


class AlertListResponse(BaseModel):
    alerts: List[AlertResponse]


class AlertSummary(BaseModel):
    """Lightweight shape embedded in WorkflowResponse.alerts — the
    session-history join only needs enough to render a card, not the full
    detail object."""

    alert_id: str
    title: Optional[str] = None
    status: str

    model_config = ConfigDict(use_enum_values=True)
