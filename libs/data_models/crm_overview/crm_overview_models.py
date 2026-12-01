"""Pydantic response models for the CRM Overview admin views.

Tenant-agnostic: nothing here knows about a specific tenant, provider or
mapper. Every additive field is ``Optional[...] = None`` per house convention,
and every ``crm_metadata``-sourced field is optional by nature — that map is
written partly by shared code and partly by the tenant mapper, so a future
tenant's mapper may simply not set a key.
"""

from typing import List, Optional

from pydantic import BaseModel


class CrmWindow(BaseModel):
    """The requested date range plus the half-open UTC window it became."""

    start_date: str
    end_date: str
    start_utc: str
    end_utc_exclusive: str
    day_count: int


class CrmSubmittedMetric(BaseModel):
    """Submitted count with the predicate that produced it, so the number is
    never read without its definition."""

    count: int
    definition: str


class CrmStuckCalls(BaseModel):
    """Stuck-in-processing count. ``caveats`` is a fixed constant, not computed:
    nothing sweeps these rows, and a phase-2 DB failure after a successful CRM
    write shows up here as a false positive."""

    count: int
    threshold_minutes: int
    definition: str
    caveats: List[str] = []


class CrmSummary(BaseModel):
    window: CrmWindow
    submitted: CrmSubmittedMetric
    stuck_processing: CrmStuckCalls


class CrmUserRow(BaseModel):
    """One row of the users table. ``user_id`` / ``email_id`` / ``role_name``
    are None when no ``users`` row matches the call owner's provider user id."""

    provider_user_id: Optional[str] = None
    user_id: Optional[str] = None
    full_name: Optional[str] = None
    email_id: Optional[str] = None
    role_name: Optional[str] = None
    submitted_count: int = 0
    stuck_count: int = 0
    # max(crm_call_records.updated_at): there is no submitted_at column anywhere.
    last_submitted_at: Optional[str] = None


class CrmSessionUser(BaseModel):
    user_id: Optional[str] = None
    full_name: Optional[str] = None
    email_id: Optional[str] = None
    provider_user_id: Optional[str] = None


class CrmSessionCall(BaseModel):
    status: Optional[str] = None
    direction: Optional[str] = None
    provider: Optional[str] = None
    external_call_id: Optional[str] = None
    call_datetime: Optional[str] = None
    payload_bytes: Optional[int] = None
    http_status: Optional[str] = None
    is_stuck: bool = False
    call_type: Optional[str] = None


class CrmAuditLocation(BaseModel):
    """Where this row's audit artifacts live, as the generic storage browser
    addresses them: a scope name and a path relative to that scope. No bucket
    and no absolute key ever reach the client."""

    scope: str
    path: str


class CrmSessionRow(BaseModel):
    session_id: str
    session_type: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    user: Optional[CrmSessionUser] = None
    crm: Optional[CrmSessionCall] = None
    # None when the row stored no keys, or stored them in a bucket this scope
    # doesn't resolve to — the frontend then renders no "open audit" affordance.
    storage: Optional[CrmAuditLocation] = None
    # Deep link to the call's own record in the CRM. Null on the same terms as
    # ``storage``: the row carries no external call id, or the tenant configured
    # no record-URL template. Both are ordinary states rather than errors, and
    # the frontend simply renders no "open in CRM" affordance.
    crm_call_url: Optional[str] = None
