"""Response models for the IO Alerts / Insight Summary screens.

Shapes match docs/io_alerts_api_contract.md field-for-field. Fields that the
FE mockups show but the pipeline cannot fill yet are typed Optional and
documented here rather than omitted, so the contract is stable once a source
appears and the FE does not need a second integration pass.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class IOEntity(BaseModel):
    """The HCP or account an alert / summary is about.

    The FE renders a qualifier line under the name, and which field fills it
    depends on `type`: `specialty` for HCPs, `account_level` for accounts.
    They are mutually exclusive by construction -- the pipeline only sets
    specialty on person accounts and only sets account_level on business
    accounts -- so the caller switches on `type` rather than guessing.
    """

    type: Optional[str] = Field(None, description="'account' | 'hcp'")
    name: Optional[str] = None
    location: Optional[str] = Field(
        None, description="Pre-joined 'City, ST' convenience string"
    )
    specialty: Optional[str] = Field(
        None, description="HCP rows only; always null when type == 'account'"
    )
    account_level: Optional[str] = Field(
        None,
        description=(
            "Account rows only -- the OPAL hierarchy tier from "
            "Account.JJ_Account_Level__c, e.g. 'L2-Health System', "
            "'L4–Owner Subsidiary'. This is the account-side counterpart "
            "to `specialty` and is what the FE should render under the name "
            "when type == 'account'. Null for HCPs, and also null for the "
            "~46% of business accounts J&J has not tagged."
        ),
    )
    address: Optional[str] = Field(
        None,
        description=(
            "Full one-line address, pre-joined from the street lines plus "
            "city/state/postal code, e.g. '1250 Medical Plaza Dr, Suite 400, "
            "Houston, TX 77030'. Null only when the account has no address "
            "record at all."
        ),
    )
    address_line_1: Optional[str] = Field(
        None, description="Street line 1 (Crm stores this on Address_vod__c.Name)"
    )
    address_line_2: Optional[str] = Field(None, description="Suite / floor, if any")
    city: Optional[str] = None
    state: Optional[str] = None
    postal_code: Optional[str] = None
    clienta_id: Optional[str] = None
    territory: Optional[str] = Field(
        None, description="Salesforce Territory2.Name, e.g. '250-OL-2340002'"
    )


class IOAlertItem(BaseModel):
    id: str
    external_ref: Optional[str] = None
    title: Optional[str] = None
    body: Optional[str] = Field(
        None,
        description=(
            "Null for alerts today — the pipeline does not populate body for "
            "this category. `reason_for_alert` is the closest real field. See "
            "Gap 4 in the API contract."
        ),
    )
    reason_for_alert: Optional[str] = Field(
        None, description="sugtn.reasn — returned so the FE can use it for the callout"
    )
    status: Optional[str] = Field(
        None,
        description=(
            "Active | Completed | Dismissed | Expired, or NULL. This is "
            "alerts.alert_sync_status, NOT the alerts.status column (which "
            "holds an unrelated pending/approved/synced vocabulary). "
            "ALWAYS NULL for FRM/WithMe rows: that feed has no status "
            "concept, and the 'Active' it carries in the column exists only "
            "to keep the row visible to the IO queries. Render the usual "
            "absent-value placeholder, as for expiry_date and created_at."
        ),
    )
    expiry_date: Optional[str] = Field(
        None,
        description=(
            "ALWAYS NULL for FRM/WithMe rows -- that feed carries no expiry, "
            "and business confirmed its `Due Date` column means something "
            "else."
        ),
    )
    created_at: Optional[str] = Field(
        None,
        description=(
            "Source's own created timestamp (sugtn.postd_dt). ALWAYS NULL for "
            "FRM/WithMe rows -- that feed has no date column and the pipeline "
            "deliberately does not synthesise one."
        ),
    )
    priority_score: Optional[str] = Field(
        None, description="sugtn.acct_prty_scor, as stored (string form)"
    )
    brand: Optional[str] = Field(
        None,
        description=(
            "FRM/WithMe rows only, e.g. 'INLEXZO'. NULL for DDS rows -- that "
            "feed has no brand concept, so the absence is data rather than a "
            "gap. Returned verbatim: alerts carry a single value today, but "
            "summaries can carry a comma-separated list ('INLEXZO,RYB-LAZ'), "
            "so do not assume one brand."
        ),
    )
    source: Optional[str] = Field(
        None,
        description=(
            "'dds' | 'frm' -- which feed produced the row. Returned so the "
            "caller can tell them apart; the FRM 'Brand instead of Status' "
            "column is chosen per USER from the persona in /api/auth/me, not "
            "per row, but this keeps a per-row decision possible if an FRM "
            "rep ever receives a DDS alert."
        ),
    )
    entity: IOEntity


class IOAlertListResponse(BaseModel):
    total: int
    returned: int
    limit: int
    offset: int
    items: List[IOAlertItem]


class IOInsightSummary(BaseModel):
    id: str
    title: Optional[str] = Field(
        None,
        description=(
            "ALWAYS NULL TODAY. The FE mockup shows a title per summary card, "
            "but the source provides none and multi-section bodies are "
            "deliberately not split. See Gap 5 in the API contract."
        ),
    )
    body: Optional[str] = Field(
        None, description="HTML-stripped insight narrative, sections unsplit"
    )
    updated_at: Optional[str] = None


class IOInsightSummaryGroup(BaseModel):
    entity: IOEntity
    summary_count: int = Field(
        ...,
        description=(
            "Number of stored rows for this entity — NOT the number of "
            "'[IO] ... SUPER SUMMARY' sections a reader sees, since bodies are "
            "not split. See Gap 5."
        ),
    )
    updated_at: Optional[str] = Field(None, description="Most recent summary's date")
    summaries: List[IOInsightSummary]


class IOInsightSummaryListResponse(BaseModel):
    total: int
    returned: int
    limit: int
    offset: int
    items: List[IOInsightSummaryGroup]
