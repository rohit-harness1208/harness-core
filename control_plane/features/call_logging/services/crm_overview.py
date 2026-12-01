"""CRM Overview metric composition. No SQL text, no HTTP types, no tenant hooks.

Sync repository functions are read-only aggregates, so they are invoked with
``asyncio.to_thread`` from here (same pattern as admin user management and the
partner CRM service).

Copied from ``crm_overview/services/crm_overview_service.py``. Changes: the
repository functions are this feature's copy, each in its own
``transaction()`` (each old function opened its own session); the audit scope
is this feature's ``CRM_AUDIT_SCOPE`` (the scope the old code looked up by
name) with the storage connector's path helpers; the CRM record links use this
feature's copies of ``BuildRecordLink`` and ``TenantSettingsConfig``.
"""

import asyncio
from datetime import date, datetime, timezone
from typing import Any, Optional

from libs.commons.utils.date_window import utc_day_window
from libs.data_models.crm_overview.crm_overview_models import (
    CrmAuditLocation,
    CrmSessionCall,
    CrmSessionRow,
    CrmSessionUser,
    CrmStuckCalls,
    CrmSubmittedMetric,
    CrmSummary,
    CrmUserRow,
    CrmWindow,
)
from libs.logging.logging import get_logger

from control_plane.connectors.storage import s3_browse as s3_browser
from control_plane.features.call_logging.domain.audit_storage import CRM_AUDIT_SCOPE
from control_plane.features.call_logging.repositories import crm_overview as repo
from control_plane.features.call_logging.repositories.crm_overview import (
    CrmOverviewRepository,
)
from control_plane.features.call_logging.services.stores import one_transaction

count_submitted = one_transaction(CrmOverviewRepository, "count_submitted")
count_stuck = one_transaction(CrmOverviewRepository, "count_stuck")
list_users_by_submitted = one_transaction(
    CrmOverviewRepository, "list_users_by_submitted"
)
list_sessions = one_transaction(CrmOverviewRepository, "list_sessions")

logger = get_logger(__name__)

# The scope the CRM audit artifacts live under. The browser itself knows nothing
# about CRM; this is the CRM side naming the scope it wants opened.
AUDIT_SCOPE_NAME = "crm-audit"

# Artifact folders written under a session folder. Used only to trim a stored
# key's parent prefix back to the session folder, so the browser opens where
# request/, response/, detailed_records/ and metadata.json are all visible at
# once. The browser holds none of these names.
_ARTIFACT_FOLDERS = frozenset({"request", "response", "detailed_records", "archives"})

# Fixed, not computed — see the stuck predicate's known failure modes.
STUCK_CAVEATS = [
    "no sweeper exists; these rows never self-heal",
    "a phase-2 DB failure after a successful CRM write is a false positive",
]

# Order in which a row's stored keys are consulted to locate its audit folder.
_LOCATION_KEY_COLUMNS = (
    "request_s3_key",
    "response_s3_key",
    "composite_s3_key",
    "payload_s3_key",
    "frontend_request_s3_key",
    "metadata_response_s3_key",
    "detailed_s3_key",
)


def _iso_z(value: Any) -> Optional[str]:
    if not isinstance(value, datetime):
        return None
    dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _full_name(first: Any, last: Any) -> Optional[str]:
    name = " ".join(part for part in [first, last] if part).strip()
    return name or None


def _resolve_audit_scope() -> tuple[Any, Optional[str]]:
    """``(scope, bucket)`` for the audit scope; bucket None when unconfigured.

    An unconfigured bucket is not an error for these endpoints — the rows are
    still listable, they just carry no storage location.
    """
    scope = CRM_AUDIT_SCOPE  # the registry's AUDIT_SCOPE_NAME entry
    try:
        return scope, s3_browser.resolve_bucket(scope)
    except s3_browser.StorageNotConfiguredError as exc:
        logger.warning("crm_overview: audit storage location unavailable: %s", exc)
        return scope, None


def _derive_storage(
    row: dict, scope: Any, scope_bucket: Optional[str]
) -> Optional[CrmAuditLocation]:
    """The ``{scope, path}`` pair that opens this row's audit folder.

    Derived from the row's own key columns, never from a path template, and
    without touching S3 (one listing per row per page would be the alternative).
    Returns None when the row stored no keys at all, or when the row's own
    ``s3_bucket`` differs from the bucket this scope resolves to — such a row
    isn't addressable through this scope, and listing a *different* bucket under
    a scope that claims otherwise would be a lie.
    """
    if not scope_bucket:
        return None

    row_bucket = (row.get("s3_bucket") or "").strip()
    if row_bucket and row_bucket != scope_bucket:
        return None

    key = next((row.get(col) for col in _LOCATION_KEY_COLUMNS if row.get(col)), None)
    if not key:
        return None

    relative = s3_browser.relative_path(scope, key)
    if relative is None:
        return None

    parent = relative.rsplit("/", 1)[0] if "/" in relative else ""
    segments = [seg for seg in parent.split("/") if seg]
    for index, segment in enumerate(segments):
        if segment in _ARTIFACT_FOLDERS:
            segments = segments[:index]
            break

    return CrmAuditLocation(scope=scope.name, path="/".join(segments))


def _crm_call_urls(tenant: str, rows: list[dict]) -> list[Optional[str]]:
    """Each row's "open in CRM" deep link, in row order (None where there is
    none).

    Reuses the v2 CRM resolver instead of assembling a URL here: the per-tenant
    template lives in ``tenant_settings`` under ``crm_crm_record_url``
    (``TenantSettingsConfig.get_record_url_template``) and the URL shape comes
    from ``connectors.crm.crm.links.build_record_url``, both wrapped
    by ``BuildRecordLink`` — the same resolver the v2 CRM form/submit routes and
    the calendar use, so an admin sees exactly the link the rep would.

    ``BuildRecordLink`` caches the template per tenant, so one page of rows
    costs one ``tenant_settings`` read regardless of row count. It returns None
    rather than raising for a row with no external call id, an unconfigured
    template, or a failed settings read — so a missing template can never fail
    a listing.

    Sync (that settings read is sync), hence the ``asyncio.to_thread`` at the
    call site, like the repository calls.
    """
    from control_plane.features.call_logging.services.adapters.tenant_settings_config import (  # noqa: E501
        TenantSettingsConfig,
    )
    from control_plane.features.call_logging.services.build_record_link import (
        BuildRecordLink,
    )

    link = BuildRecordLink(TenantSettingsConfig())
    return [link.execute(tenant, row.get("external_call_id")) for row in rows]


class CrmOverviewService:
    """Static methods only: no tenant lookup, no provider hook, no env reads."""

    @staticmethod
    async def get_summary(
        tenant: str,
        start_date: date,
        end_date: date,
        stuck_after_minutes: int,
    ) -> dict:
        """KPIs 1-2. A tenant with no CRM rows gets zeros — that is the empty
        state, and there is no separate code path for it."""
        start_dt, end_dt, day_count = utc_day_window(start_date, end_date)

        submitted, stuck = await asyncio.gather(
            asyncio.to_thread(count_submitted, tenant, start_dt, end_dt),
            asyncio.to_thread(count_stuck, tenant, stuck_after_minutes),
        )

        return CrmSummary(
            window=CrmWindow(
                start_date=start_date.isoformat(),
                end_date=end_date.isoformat(),
                start_utc=_iso_z(start_dt) or "",
                end_utc_exclusive=_iso_z(end_dt) or "",
                day_count=day_count,
            ),
            submitted=CrmSubmittedMetric(
                count=submitted, definition=repo.SUBMITTED_DEFINITION
            ),
            stuck_processing=CrmStuckCalls(
                count=stuck,
                threshold_minutes=stuck_after_minutes,
                definition=repo.STUCK_DEFINITION.format(minutes=stuck_after_minutes),
                caveats=list(STUCK_CAVEATS),
            ),
        ).model_dump()

    @staticmethod
    async def list_users(
        tenant: str,
        start_date: date,
        end_date: date,
        stuck_after_minutes: int,
        sort: str = "submitted_desc",
        page: int = 1,
        limit: int = 25,
    ) -> tuple[list[dict], int]:
        """KPI 3 — one page of owner-attributed submit counts, plus the total."""
        start_dt, end_dt, _day_count = utc_day_window(start_date, end_date)
        rows, total = await asyncio.to_thread(
            list_users_by_submitted,
            tenant,
            start_dt,
            end_dt,
            stuck_after_minutes,
            sort,
            page,
            limit,
        )

        users = [
            CrmUserRow(
                provider_user_id=row.get("provider_user_id"),
                user_id=str(row["user_id"]) if row.get("user_id") else None,
                full_name=_full_name(row.get("first_name"), row.get("last_name")),
                email_id=row.get("email_id"),
                role_name=row.get("role_name"),
                submitted_count=int(row.get("submitted_count") or 0),
                stuck_count=int(row.get("stuck_count") or 0),
                last_submitted_at=_iso_z(row.get("last_submitted_at")),
            ).model_dump()
            for row in rows
        ]
        return users, total

    @staticmethod
    async def list_sessions(
        tenant: str,
        start_date: date,
        end_date: date,
        stuck_after_minutes: int,
        session_id: str | None = None,
        q: str | None = None,
        status: str | None = None,
        page: int = 1,
        limit: int = 25,
    ) -> tuple[list[dict], int]:
        """KPI 4's table. Issues zero S3 calls — each row's storage location is
        derived from its own key columns — and one ``tenant_settings`` read for
        the CRM record-URL template, shared by every row on the page."""
        start_dt, end_dt, _day_count = utc_day_window(start_date, end_date)
        rows, total = await asyncio.to_thread(
            list_sessions,
            tenant,
            start_dt,
            end_dt,
            stuck_after_minutes,
            session_id,
            q,
            status,
            page,
            limit,
        )

        scope, scope_bucket = _resolve_audit_scope()
        call_urls = await asyncio.to_thread(_crm_call_urls, tenant, rows)
        sessions = [
            CrmSessionRow(
                session_id=row.get("session_id") or "",
                session_type=row.get("session_type"),
                created_at=_iso_z(row.get("session_created_at")),
                updated_at=_iso_z(row.get("session_updated_at")),
                user=CrmSessionUser(
                    user_id=str(row["user_id"]) if row.get("user_id") else None,
                    full_name=_full_name(row.get("first_name"), row.get("last_name")),
                    email_id=row.get("email_id"),
                    provider_user_id=row.get("user_provider_user_id"),
                ),
                crm=CrmSessionCall(
                    status=row.get("status"),
                    direction=row.get("direction"),
                    provider=row.get("provider"),
                    external_call_id=row.get("external_call_id"),
                    call_datetime=_iso_z(row.get("call_datetime")),
                    payload_bytes=row.get("payload_bytes"),
                    http_status=row.get("http_status"),
                    is_stuck=bool(row.get("is_stuck")),
                    call_type=row.get("call_type"),
                ),
                storage=_derive_storage(row, scope, scope_bucket),
                crm_call_url=call_url,
            ).model_dump()
            for row, call_url in zip(rows, call_urls)
        ]
        return sessions, total
