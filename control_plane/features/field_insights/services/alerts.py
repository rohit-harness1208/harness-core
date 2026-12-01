"""Orchestration for the read-only Alerts API — list + session-join.

Every alert is fetched live from the tenant's AlertSourceProvider (see
libs.alerts.alert_live_source) on every call and filtered in-app; nothing is
persisted. Decisions (approve/decline) are no longer part of this feature —
the panel only displays what's in the alert.

Copied from ``alerts/services/alert_service.py``. Changes:

- the two refusals raise ``RequestRejected`` (same status and detail) instead
  of FastAPI's ``HTTPException``; the route turns it back into the same
  ``HTTPException`` at the call site;
- the rep identity lookups go through ``AlertIdentityRepository`` in one
  transaction each (module-level helpers keep the old ``repo.*`` names), and
  the admin-override lookup through auth's ``UserLookupService`` (the recorded
  copy of ``get_acl_entry_by_provider_user_id``);
- the tenant is ``deployment.tenant_name`` (``TENANT_NAME``), read when used;
- ``User`` is the auth copy; the live pull is this feature's copy of
  ``libs/alerts/alert_live_source.py``.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import List, Optional

from libs.data_models.alerts.alert_models import (
    AlertResponse,
    AlertStatus,
    AlertSummary,
)
from libs.logging.logging import get_logger

from control_plane.auth import User
from control_plane.auth.services.users import UserLookupService
from control_plane.config import get_settings
from control_plane.database.engine import transaction
from control_plane.features.field_insights.domain.alert_poll_models import (
    NormalizedAlert,
)
from control_plane.features.field_insights.domain.errors import RequestRejected
from control_plane.features.field_insights.extension_points import LiveAlertSource
from control_plane.features.field_insights.repositories.alerts import (
    AlertIdentityRepository,
)
from control_plane.features.field_insights.services.alert_live_source import (
    get_pending_alerts_live,
)
from control_plane.tenancy import client_extensions

logger = get_logger(__name__)


def _resolve_wwid_by_email(email: str) -> Optional[str]:
    with transaction() as db:
        return AlertIdentityRepository(db).resolve_wwid_by_email(email)


def _rep_display_name(email: str) -> Optional[str]:
    with transaction() as db:
        return AlertIdentityRepository(db).rep_display_name(email)


# The old module imported ``alert_repository as repo``; same names here.
repo = SimpleNamespace(
    resolve_wwid_by_email=_resolve_wwid_by_email,
    rep_display_name=_rep_display_name,
)


def get_acl_entry_by_provider_user_id(provider_user_id: str):
    return UserLookupService().get_acl_entry_by_provider_user_id(provider_user_id)


# The alert source's own status vocabulary -> Harness' display vocabulary. sent_to_crm is
# the only value that doesn't pass through as-is: it means some other
# channel already decided this alert, which Harness has always displayed as
# "synced".
_SOURCE_STATUS_MAP = {
    "pending": AlertStatus.PENDING.value,
    "approved": AlertStatus.APPROVED.value,
    "declined": AlertStatus.DECLINED.value,
    "sent_to_crm": AlertStatus.SYNCED.value,
}


def _display_status(normalized: NormalizedAlert) -> str:
    return _SOURCE_STATUS_MAP.get(normalized.source_status, AlertStatus.PENDING.value)


def _as_list(value) -> Optional[List[str]]:
    """territories/selling_division are documented as arrays, but at least
    one locally-seeded test row stored a bare string — coerce defensively
    rather than 500 on a shape AIDA's real contract doesn't actually send."""
    if value is None:
        return None
    if isinstance(value, list):
        return value
    return [value]


def _to_alert_response(
    normalized: NormalizedAlert, rep_name: Optional[str]
) -> AlertResponse:
    attributes = normalized.attributes or {}
    return AlertResponse(
        # No DB id exists anymore — AIDA's own content_id is the identifier.
        # Not guaranteed unique per AIDA's contract, but decisions (the one
        # thing that needed a hard uniqueness guarantee) no longer exist.
        alert_id=normalized.external_ref,
        status=_display_status(normalized),
        title=normalized.title,
        body=normalized.body,
        alert_type=normalized.alert_type,
        entity_type=normalized.entity_type,
        brand=attributes.get("brand"),
        persona=attributes.get("persona"),
        account_id=normalized.account_id,
        account_name=normalized.account_name,
        hcp_name=normalized.hcp_name,
        # Not in AIDA's contract today — same as before this change.
        expiry_date=None,
        reason_for_alert=None,
        session_ids=normalized.session_ids or [],
        created_at=normalized.source_created_at.isoformat()
        if normalized.source_created_at
        else None,
        call_timestamp=normalized.call_timestamp.isoformat()
        if normalized.call_timestamp
        else None,
        territories=_as_list(attributes.get("territories")),
        selling_division=_as_list(attributes.get("selling_division")),
        rep_id=normalized.external_rep_id,
        rep_name=rep_name,
    )


def _matches_rep(
    normalized: NormalizedAlert, rep_email: str, rep_wwid: Optional[str]
) -> bool:
    if normalized.rep_email and normalized.rep_email.strip().lower() == rep_email:
        return True
    if (
        rep_wwid
        and normalized.external_rep_id
        and str(normalized.external_rep_id) == rep_wwid
    ):
        return True
    return False


class AlertService:
    @staticmethod
    async def list_alerts(
        user: User,
        status: Optional[str] = None,
        brand: Optional[str] = None,
        alert_type: Optional[str] = None,
        provider_user_id: Optional[str] = None,
    ) -> List[AlertResponse]:
        rep_email = user.email

        if provider_user_id and provider_user_id != user.provider_user_id:
            # Admin override, already authorized by the route (via the
            # HCP-directory's _resolve_provider_user_id) — same "view another
            # field user's data" convention the HCP directory/territory use.
            target = get_acl_entry_by_provider_user_id(provider_user_id)
            if not target:
                raise RequestRejected(status_code=404, detail="Field user not found")
            rep_email = target["email_id"]

        if not rep_email:
            raise RequestRejected(
                status_code=400,
                detail="User has no resolved email — cannot look up alerts",
            )
        rep_email = rep_email.strip().lower()

        # Every alert this call returns belongs to the SAME rep, so resolve
        # identity once rather than per-record.
        t0 = time.monotonic()
        rep_wwid = repo.resolve_wwid_by_email(rep_email)
        rep_name = repo.rep_display_name(rep_email)
        t1 = time.monotonic()

        tenant_id = get_settings().deployment.tenant_name
        provider = client_extensions(tenant_id).get(LiveAlertSource)
        all_alerts = await get_pending_alerts_live(provider)
        t2 = time.monotonic()

        mine = [a for a in all_alerts if _matches_rep(a, rep_email, rep_wwid)]

        if status:
            mine = [a for a in mine if _display_status(a) == status]
        if alert_type:
            mine = [a for a in mine if a.alert_type == alert_type]
        if brand:
            # brand isn't a first-class field — it lives in the tenant's
            # attributes bag (see the Alert Normalizer mapping).
            mine = [a for a in mine if (a.attributes or {}).get("brand") == brand]

        # Newest first, nulls last — matches the old DB-backed ORDER BY and
        # is what lets the FE merge a background refetch into the existing
        # list positionally instead of re-sorting client-side.
        mine.sort(
            key=lambda a: (a.source_created_at is not None, a.source_created_at),
            reverse=True,
        )

        result = [_to_alert_response(a, rep_name=rep_name) for a in mine]
        t3 = time.monotonic()

        logger.info(
            "alerts list_alerts timing: identity_resolution=%.3fs live_pull=%.3fs "
            "filter_and_map=%.3fs total=%.3fs rep_email=%s matched=%d",
            t1 - t0,
            t2 - t1,
            t3 - t2,
            t3 - t0,
            rep_email,
            len(result),
        )
        return result

    # UNUSED: no callers on dev as of 2026-11-04; copied by the copy rule,
    # review after the refactor.
    @staticmethod
    async def get_alerts_for_session(
        tenant_id: str, session_id: str
    ) -> List[AlertSummary]:
        """Powers the session-history join in WorkflowResponse.alerts. Not
        rep-scoped, matching the old DB query's behavior — a session's
        linked alerts are found by session_id membership alone."""
        provider = client_extensions(tenant_id).get(LiveAlertSource)
        all_alerts = await get_pending_alerts_live(provider)
        matches = [a for a in all_alerts if session_id in (a.session_ids or [])]
        return [
            AlertSummary(
                alert_id=a.external_ref, title=a.title, status=_display_status(a)
            )
            for a in matches
        ]
