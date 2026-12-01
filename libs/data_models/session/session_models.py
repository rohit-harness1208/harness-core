from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel


class SessionListItem(BaseModel):
    session_id: str
    session_title: str
    session_type: str
    created: int
    last_modified: int
    source: Optional[str] = None
    # Whether this call counts as submitted, from either of two signals: this
    # session's own crm_call_records row is SUBMITTED to the CRM, or - failing
    # that - its "Agree & Submit" request is processing or submitted
    # (sessions.submission_status, falling back to whether a
    # post_call_feature_extractions row exists), which covers reps with no CRM
    # integration.
    # Mirrors WorkflowResponse.crm_call_logged so the session-history list
    # doesn't require a follow-up GET /api/session/{id} per row just to know
    # submitted-vs-not. Name kept as-is: the frontend reads it today.
    crm_call_logged: bool = False
    # Which signal decided crm_call_logged: "crm" when the CRM says submitted,
    # "post_call" when only the post-call extraction exists, None when the
    # session is not submitted.
    submission_source: Optional[str] = None


class SessionListResponse(BaseModel):
    sessions: List[SessionListItem]


class SessionAccount(BaseModel):
    id: str  # HCP / HCO id from the session extract
    name: Optional[str] = None
    type: Literal["hcp", "hco"]


class SessionListItemV2(SessionListItem):
    pin_flag: bool = False
    accounts: List[SessionAccount] = []


class SessionListResponseV2(BaseModel):
    sessions: List[SessionListItemV2]
    # Same shape as GET /session/search's pagination block.
    pagination: Dict[str, Any]


class HCPInfo(BaseModel):
    hcp_name: str
    site: str


class PostCallSessionItem(BaseModel):
    created_at: int
    updated_at: int
    start_timestamp: str
    end_timestamp: str
    start_timestamp_utc: Optional[str] = ""
    end_timestamp_utc: Optional[str] = ""
    timezone: Optional[str] = ""
    location: str
    hcp: HCPInfo
    text_summary: str
    user_id: str
    session_id: str
    actions: Optional[List[str]]
    # The CRM call this session is linked to (crm_call_records), if any — lets
    # the calendar merge this session's pill with the matching CRM v2 calendar
    # event instead of showing both as separate entries for the same call.
    external_call_id: Optional[str] = None


class PostCallSessionListResponse(BaseModel):
    sessions: List[PostCallSessionItem]
