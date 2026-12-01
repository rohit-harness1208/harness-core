"""CallLogEntry — neutral descriptor of one CRM call to persist.

Produced by the tenant mapper (``build_call_log_entry``) from the composite +
transport payload; consumed by the persistence adapter to write S3 bodies + the
``crm_call_records`` row. Deliberately CRM-agnostic: promoted columns + a
string->string ``crm_metadata`` map. No Crm field names leak past the mapper.

Copied from ``integrations/v2/domain/models/call_log.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from dataclasses import dataclass, field


class CrmCallStatus:
    """Our lifecycle status for a logged CRM call — decoupled from the CRM's own
    picklist values (Saved_vod/Submitted_vod). This is the row's authoritative state
    from our perspective; the raw CRM status is kept in crm_metadata.crm_status."""

    DRAFT = "DRAFT"  # created locally, not yet sent to the CRM
    PROCESSING = "PROCESSING"  # write in flight (set before the CRM call returns)
    SAVED = "SAVED"  # saved to the CRM as a draft (CRM Saved_vod)
    SUBMITTED = "SUBMITTED"  # finalized in the CRM (CRM Submitted_vod)
    PLANNED = "PLANNED"  # a planned call
    FAILED = "FAILED"  # the write failed (5xx / guard rail / timeout / …)


# CRM Status_vod__c → our lifecycle status (inbound sync + resolving a write's
# intended action to an outcome).
_CRM_STATUS = {
    "Saved_vod": CrmCallStatus.SAVED,
    "Submitted_vod": CrmCallStatus.SUBMITTED,
    "Planned_vod": CrmCallStatus.PLANNED,
}


def from_crm_status(crm_status: str | None) -> str | None:
    """Map a CRM Status_vod__c to our enum (None if unknown/absent)."""
    return _CRM_STATUS.get(crm_status or "")


@dataclass
class CallLogEntry:
    tenant: str
    provider: str  # 'crm-salesforce' | 'ExternalWriter'
    direction: str = "outbound"  # 'outbound' | 'inbound'

    # identity / promoted columns
    session_id: str | None = None
    external_call_id: str | None = None
    provider_user_id: str | None = None
    status: str | None = None
    call_datetime: str | None = None  # ISO string; repo casts to timestamptz

    # dynamic string->string map (see the migration's catalog)
    crm_metadata: dict = field(default_factory=dict)

    # bodies for S3 (not stored in PG) — set on the request/result phases
    composite: dict | None = None
    payload: dict | None = None  # transport payload actually sent
    # The raw request the FRONTEND sent us — {values, context} as received, before
    # request-mapping/enrichment. Logged verbatim for tracing (e.g. "what did the
    # rep's browser actually submit"), independent of composite/payload (which are
    # OUR transformed shapes sent onward to the CRM).
    frontend_request: dict | None = None
