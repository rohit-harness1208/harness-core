"""Business logic for the partner-facing CRM call-history read API — see
"acme <> iConnect - AIDA Voice Call History API" for the reference
contract this was built against.

Read-only: lists a rep's post-call sessions (or all reps' if no email is
given), joined against crm_call_records for CRM-submission state. No side
effects, so per the contract's own error table a 500 here is always safe
for the caller to retry.

Two separate identity concepts, deliberately kept apart:
- WHO WROTE THE SESSION (role/admin-exclusion check) — resolved via
  Session.user_id, which is the *author's* auth-broker subject, never the
  impersonation target. Joined on User.auth_broker_sub == Session.user_id
  OR User.id::text == Session.user_id (unconditionally — NOT gated on
  auth_broker_sub IS NULL the way compliance_repository.py's docstring
  describes it). Verified live against this tenant's real data:
  auth_broker_sub alone only matched 347/571 (61%) of real post_call
  sessions — the other 224 have session.user_id populated with the
  internal users.id UUID instead of a real Cognito sub, a pre-existing
  data-population inconsistency that predates this endpoint. Gating the
  id::text fallback on auth_broker_sub IS NULL (as tried first) silently
  dropped 90 of those 224 legitimate rep sessions: their author's
  auth_broker_sub had since been backfilled (a later real login), so the
  guard suppressed the very id::text match those old rows still need.
  The unconditional OR recovers all 224 with zero ambiguity — confirmed
  no session in this tenant's data matches two different users under it,
  which would require a user's auth_broker_sub (an opaque ~40+ char
  Cognito/AAD token) to collide with a different user's UUID string, not
  practically possible. Do NOT join this check on provider_user_id: that
  field carries the impersonation TARGET on "test as rep" flows (an
  admin's provider_user_id is the rep they're acting as, while user_id
  stays the admin's own sub), so joining the role check on it evaluates
  the wrong person's role and lets impersonated admin sessions leak
  through as if they were the rep's.
- WHICH REP THE CALL IS ABOUT (data attribution — the ?email= filter and
  the all-reps email display) — resolved via provider_user_id, which is
  self-consistent for every session that passes the author check above
  (verified: all 224 "user"-role-authored sessions have provider_user_id
  matching their own author's provider_user_id). This is intentionally a
  different join key from the one above; conflating them is exactly the
  bug being avoided.
- submitted_at is sourced from crm_call_records.updated_at as-is. That column
  is only an approximation of "when submitted" (it's also bumped by later,
  unrelated upserts to the same row) — there is no authoritative
  submitted-at timestamp anywhere yet. Flagged, not silently hidden.
- Only sessions whose true author is a "user"-role account are ever
  returned — an admin's own post-call sessions, AND any session they
  logged while impersonating a rep, are excluded. Same role gate
  polaris_post_call_repository and compliance_repository.py already apply
  for this exact reason.
- role_name == "user" alone is NOT sufficient to mean "a real working
  field rep" — confirmed live: an account can hold role "user" while never
  having been assigned a persona/territory at all (persona_mapping has no
  row for them), e.g. a leftover test/QA account that authored real
  sessions under its own identity (not impersonation — auth_broker_sub
  matched directly). compliance_repository.py already requires persona_mapping
  membership on top of the role check for exactly this reason; this endpoint
  now does too (an INNER JOIN, not a filter — persona_mapping has a
  UniqueConstraint on (tenant_id, user_id), so this can't multiply rows).

Copied from ``partner_api/services/crm_calls_service.py``. Changes: the queries
are in ``repositories/partner_calls.py`` (unchanged), run in one
``transaction()`` as they shared one session; the CRM records read is this
feature's ``find_outbound_records_for_sessions`` in its own transaction, as
before.
"""

import math
import re
from datetime import date, datetime, timezone
from typing import Optional

from libs.logging.logging import get_logger

from control_plane.database.engine import transaction
from control_plane.features.call_logging.repositories.partner_calls import (
    PartnerCallsRepository,
)
from control_plane.features.call_logging.services.stores.crm_call_records import (
    find_outbound_records_for_sessions,
)

logger = get_logger(__name__)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

DEFAULT_PAGE = 1
DEFAULT_LIMIT = 20
MAX_LIMIT = 100
_SUBMITTED_STATUS = "SUBMITTED"

# The crm_call_records.provider values this endpoint recognizes. Same
# "exactly one live connection" assumption as the crm_name-doesn't-filter
# decision in list_rep_calls' docstring — until a tenant has a second CRM
# connection, this stays a flat set rather than a per-tenant lookup. Expand
# (and start actually filtering find_outbound_records_for_sessions by it)
# once that's no longer true.
_SUPPORTED_CRM_NAMES = {"crm-salesforce"}


class InvalidEmailError(Exception):
    """Present-but-malformed email query param -> 400 INVALID_EMAIL."""


class RepNotFoundError(Exception):
    """Well-formed email with no matching user row -> 404 REP_NOT_FOUND."""


class UnknownCrmError(Exception):
    """crm_name doesn't match any CRM connection this endpoint recognizes ->
    404 CRM_NOT_FOUND. Without this, a typo'd or made-up crm_name silently
    returned real data instead of erroring (crm_name isn't used to filter
    crm_call_records — see list_rep_calls' docstring), which is exactly the
    kind of caller mistake this catches before it looks like a real result."""


def is_valid_email(email: str) -> bool:
    return bool(_EMAIL_RE.match(email.strip()))


def _iso_z(value: Optional[datetime]) -> Optional[str]:
    """ISO-8601 UTC with a literal 'Z' suffix, matching the contract's
    example payloads exactly (not Python's default +00:00 offset)."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_call_record(
    session_id: str,
    created_at: Optional[datetime],
    provider_user_id: Optional[str],
    echo_email: Optional[str],
    email_by_provider_user_id: dict,
    crm_record: Optional[dict],
) -> dict:
    """Pure mapping from one session row + its (optional) crm_call_records
    row to one contract ``Calls[]`` entry. Split out from list_rep_calls so
    the saved/completed + submitted_at gating logic is testable without a
    database.

    - status: "completed" only when an outbound row exists AND its status is
      SUBMITTED; everything else (no row, or DRAFT/PROCESSING/SAVED/PLANNED/
      FAILED) collapses to "saved".
    - submitted_at: only populated alongside "completed" — never guess a
      submission time for a call that (per our own data) was never submitted.
    - user_email: echoes the caller's ?email= as-is when given; otherwise
      falls back to the session owner's own on-file email (batch-resolved by
      the caller via email_by_provider_user_id).
    """
    status = (
        "completed"
        if crm_record and crm_record.get("status") == _SUBMITTED_STATUS
        else "saved"
    )
    return {
        "session_id": session_id,
        "external_call_id": (crm_record or {}).get("external_call_id"),
        "user_email": echo_email
        if echo_email is not None
        else email_by_provider_user_id.get(provider_user_id),
        "status": status,
        "created_at": _iso_z(created_at),
        "submitted_at": (
            _iso_z(crm_record.get("updated_at"))
            if status == "completed" and crm_record
            else None
        ),
    }


def list_rep_calls(
    tenant_name: str,
    crm_name: str,
    email: Optional[str],
    start_date: Optional[date],
    end_date: Optional[date],
    page: int = DEFAULT_PAGE,
    limit: int = DEFAULT_LIMIT,
) -> dict:
    """Returns {"calls": [...], "count": int, "pagination": {...}}.

    tenant_name/crm_name come from the request path (see routes/crm_calls.py).
    tenant_name scopes every query below. crm_name is checked against
    _SUPPORTED_CRM_NAMES (only "crm-salesforce" exists today) but is
    deliberately NOT used to filter crm_call_records — this tenant has
    exactly one live connection, and filtering on a caller-supplied string
    we haven't agreed a contract for risks silently hiding real "completed"
    calls as "saved" if it doesn't match exactly. The membership check still
    catches a typo'd/made-up crm_name, which would otherwise silently return
    real data instead of erroring.

    Raises InvalidEmailError / RepNotFoundError / UnknownCrmError for the
    route to translate into the contract's documented error envelopes.
    """
    if (crm_name or "").strip().lower() not in _SUPPORTED_CRM_NAMES:
        raise UnknownCrmError(crm_name)

    # Must match the exact normalization crm.py:56 applies before writing
    # crm_call_records.tenant, or this join silently returns nothing on a
    # case/whitespace mismatch — every call would then misreport as "saved"
    # with a null external_call_id/submitted_at even if it was submitted.
    tenant = (tenant_name or "").strip().lower()
    with transaction() as db:
        repo = PartnerCallsRepository(db)
        rep_provider_user_id = None
        if email is not None:
            if not is_valid_email(email):
                raise InvalidEmailError(email)
            user = repo.find_user_by_email(email)
            if not user:
                raise RepNotFoundError(email)
            rep_provider_user_id = user.provider_user_id

        total, sessions = repo.page_post_call_sessions(
            rep_provider_user_id,
            email is not None,
            start_date,
            end_date,
            page,
            limit,
        )

        session_ids = [s.session_id for s in sessions]
        crm_records = find_outbound_records_for_sessions(tenant, session_ids)

        # Only needed in "all reps" mode: resolve each session's own rep
        # email in one batched query rather than one lookup per session.
        email_by_provider_user_id: dict[str, Optional[str]] = {}
        if email is None:
            provider_user_ids = [
                s.provider_user_id for s in sessions if s.provider_user_id
            ]
            if provider_user_ids:
                rows = repo.emails_by_provider_user_id(provider_user_ids)
                email_by_provider_user_id = {puid: em for puid, em in rows}

        calls = [
            build_call_record(
                session_id=s.session_id,
                created_at=s.created_at,
                provider_user_id=s.provider_user_id,
                echo_email=email,
                email_by_provider_user_id=email_by_provider_user_id,
                crm_record=crm_records.get(s.session_id),
            )
            for s in sessions
        ]

        pages = math.ceil(total / limit) if limit else 0
        return {
            "calls": calls,
            "count": len(calls),
            "pagination": {
                "total": total,
                "page": page,
                "limit": limit,
                "pages": pages,
            },
        }
