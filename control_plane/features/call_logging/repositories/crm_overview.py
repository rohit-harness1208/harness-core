"""CRM Overview reads — aggregates over crm_call_records ⋈ sessions ⋈ users.

Raw SQL, deliberately: ``crm_call_records`` has **no** SQLAlchemy model (it
exists only in migration ``c7a1f4d2e9b6``), and every aggregate here joins it to
``sessions`` and ``users``, so the whole query is text SQL rather than the
2.0-style ORM the analytics package uses. Read-only — nothing here writes.

Sync (``SyncSessionLocal``, tenant schema via the ``DATABASE_SCHEMA``
``search_path``) — same pattern as ``crm_call_records_repository``. Callers hop
these onto a thread.

Copied from ``libs/database/crm_overview_repository.py``. Changes: each
function takes the session as its first argument instead of opening its own
(``CrmOverviewRepository`` wraps them; the service runs each in its own
``transaction()``, as each old function had its own session). SQL unchanged.

Three tenant conventions meet in these joins, and getting one wrong yields an
empty result rather than an error:

- ``sessions`` has no tenant column at all — isolation is the ``search_path``.
- ``crm_call_records.tenant`` is a ``String(100)``, written
  ``.strip().lower()``-normalized by the CRM write path. Callers must pass the
  same normalized value or every join silently returns nothing.
- ``users`` is the shared identity table, scoped via ``tenant_id`` →
  ``tenants.id``, so joins to it go through ``tenants.tenant_name``.

``provider`` is deliberately not filtered on: it is nominally tenant-owned but
already hardcoded in three shared places, and every existing repo helper takes
it as optional for the same reason.
"""

from datetime import datetime
from typing import Any

from libs.logging.logging import get_logger
from sqlalchemy import text
from sqlalchemy.orm import Session

logger = get_logger(__name__)

# The two metric predicates, in one place so the API can return them verbatim
# alongside the numbers (see the ``definition`` strings in the summary payload).
SUBMITTED_DEFINITION = (
    "crm_call_records rows, direction='outbound', "
    "status IN ('SAVED','SUBMITTED'), updated_at in window"
)
STUCK_DEFINITION = (
    "direction='outbound' AND status='PROCESSING' AND external_call_id IS NULL "
    "AND updated_at < now() - {minutes} minutes"
)
# Returned verbatim on /sessions when the STUCK filter is in use, so a caller
# never has to infer that those rows ignore the date range they asked for.
STUCK_WINDOW_NOTE = (
    "Stuck rows are not limited to the requested date range. The stuck metric "
    "is a lifetime backlog (nothing sweeps PROCESSING rows), so this filter "
    "returns every stuck call in order to match the summary count."
)

_SUBMITTED_SQL = (
    "ccr.status IN ('SAVED','SUBMITTED') "
    "AND ccr.updated_at >= :start_dt AND ccr.updated_at < :end_dt"
)
# No window on the stuck predicate: nothing ever sweeps these rows (PROCESSING
# is written in one place and escaped in one place, and reconcile_call_status
# returns early without an external_call_id), so the count is historical rather
# than a live queue depth.
_STUCK_SQL = (
    "ccr.status = 'PROCESSING' AND ccr.external_call_id IS NULL "
    "AND ccr.updated_at < now() - make_interval(mins => :stuck_after_minutes)"
)

# Tenant row for the users join. Lowercased on both sides: tenant_name casing in
# the tenants table is not guaranteed to match the normalized CRM tenant key.
_TENANT_REF_SQL = "SELECT id FROM tenants WHERE lower(tenant_name) = :tenant LIMIT 1"

# Fixed ORDER BY fragments. The sort key is validated against this mapping and
# the raw value is never interpolated into SQL.
USER_SORT_ORDER_BY: dict[str, str] = {
    "submitted_desc": (
        "a.submitted_count DESC, a.last_submitted_at DESC NULLS LAST, "
        "a.provider_user_id ASC"
    ),
    "submitted_asc": (
        "a.submitted_count ASC, a.last_submitted_at ASC NULLS LAST, "
        "a.provider_user_id ASC"
    ),
    "stuck_desc": (
        "a.stuck_count DESC, a.submitted_count DESC, a.provider_user_id ASC"
    ),
    "name_asc": (
        "lower(COALESCE(NULLIF(TRIM(CONCAT_WS(' ', u.first_name, u.last_name)), ''), "
        "u.email_id, a.provider_user_id)) ASC, a.provider_user_id ASC"
    ),
}

# Row statuses a caller may filter the sessions list by. ``status`` is a
# free-text String(50) with no CHECK constraint and CrmCallStatus is a plain
# class of string constants (not an Enum), so the whitelist is enforced here
# rather than trusted from the column. STUCK and NULL_STATUS are synthetic.
SESSION_STATUS_FILTERS: tuple[str, ...] = (
    "DRAFT",
    "PROCESSING",
    "SAVED",
    "SUBMITTED",
    "PLANNED",
    "FAILED",
    "STUCK",
    "NULL_STATUS",
)

# Below this length a session_id is treated as a prefix rather than a whole id.
# The ids are opaque 255-char strings that admins paste whole, and exact
# equality uses ix_crm_call_records_session_id directly; a left-anchored LIKE
# cannot use that btree index under the default collation, so prefix search is
# only triggered by a deliberately short input.
SESSION_ID_PREFIX_MAX_LEN = 12


def count_submitted(
    session: Session, tenant: str, start_dt: datetime, end_dt: datetime
) -> int:
    """Rows matching the submitted predicate inside the half-open window."""
    sql = text(
        "SELECT COUNT(*) FROM crm_call_records ccr "
        "WHERE ccr.tenant = :tenant AND ccr.direction = 'outbound' "
        f"AND {_SUBMITTED_SQL}"
    )
    return int(
        session.execute(
            sql, {"tenant": tenant, "start_dt": start_dt, "end_dt": end_dt}
        ).scalar()
        or 0
    )


def count_stuck(session: Session, tenant: str, stuck_after_minutes: int) -> int:
    """Rows stuck in PROCESSING for longer than *stuck_after_minutes*."""
    sql = text(
        "SELECT COUNT(*) FROM crm_call_records ccr "
        "WHERE ccr.tenant = :tenant AND ccr.direction = 'outbound' "
        f"AND {_STUCK_SQL}"
    )
    return int(
        session.execute(
            sql,
            {"tenant": tenant, "stuck_after_minutes": stuck_after_minutes},
        ).scalar()
        or 0
    )


def _attributed_cte() -> str:
    """Per-owner submitted/stuck counts.

    Attribution is to ``crm_call_records.provider_user_id`` — the rep who OWNS
    the call, not the human who actually submitted it (HQ may draft on a rep's
    behalf via ``?provider_user_id=``). The submitting actor's identity is not
    stored anywhere on the row, so owner attribution is the only thing the data
    supports.
    """
    return (
        "attributed AS ("
        "SELECT ccr.provider_user_id AS provider_user_id, "
        f"COUNT(*) FILTER (WHERE {_SUBMITTED_SQL}) AS submitted_count, "
        f"MAX(ccr.updated_at) FILTER (WHERE {_SUBMITTED_SQL}) AS last_submitted_at, "
        f"COUNT(*) FILTER (WHERE {_STUCK_SQL}) AS stuck_count "
        "FROM crm_call_records ccr "
        "WHERE ccr.tenant = :tenant AND ccr.direction = 'outbound' "
        "AND ccr.provider_user_id IS NOT NULL "
        f"AND (({_SUBMITTED_SQL}) OR ({_STUCK_SQL})) "
        "GROUP BY ccr.provider_user_id)"
    )


def list_users_by_submitted(
    session: Session,
    tenant: str,
    start_dt: datetime,
    end_dt: datetime,
    stuck_after_minutes: int,
    sort: str = "submitted_desc",
    page: int = 1,
    limit: int = 25,
) -> tuple[list[dict], int]:
    """One page of ``(rows, total)`` for the users table.

    Identity columns come from ``users`` joined on ``provider_user_id`` — the
    same owner attribution the counts use — and the role name is joined through
    ``users.role_id`` (the user id), never through the provider user id.
    """
    order_by = USER_SORT_ORDER_BY.get(sort)
    if order_by is None:
        raise ValueError(f"Unsupported sort: {sort!r}")

    params: dict[str, Any] = {
        "tenant": tenant,
        "start_dt": start_dt,
        "end_dt": end_dt,
        "stuck_after_minutes": stuck_after_minutes,
        "limit": limit,
        "offset": (page - 1) * limit,
    }
    with_clause = f"WITH tenant_ref AS ({_TENANT_REF_SQL}), {_attributed_cte()} "
    joins = (
        "FROM attributed a "
        "LEFT JOIN users u ON u.provider_user_id = a.provider_user_id "
        "AND u.tenant_id = (SELECT id FROM tenant_ref) "
        "LEFT JOIN roles r ON r.id = u.role_id "
    )
    count_sql = text(f"{with_clause}SELECT COUNT(*) FROM attributed a")
    page_sql = text(
        f"{with_clause}"
        "SELECT a.provider_user_id, a.submitted_count, a.stuck_count, "
        "a.last_submitted_at, u.id AS user_id, u.email_id, u.first_name, "
        "u.last_name, r.role_name "
        f"{joins}"
        f"ORDER BY {order_by} "
        "LIMIT :limit OFFSET :offset"
    )

    total = int(session.execute(count_sql, params).scalar() or 0)
    rows = session.execute(page_sql, params).mappings().all()
    return [dict(row) for row in rows], total


def list_sessions(
    session: Session,
    tenant: str,
    start_dt: datetime,
    end_dt: datetime,
    stuck_after_minutes: int,
    session_id: str | None = None,
    q: str | None = None,
    status: str | None = None,
    page: int = 1,
    limit: int = 25,
) -> tuple[list[dict], int]:
    """One page of ``(rows, total)`` for the sessions table.

    The sessions→users resolution is a LATERAL with the **dual** join condition
    (``auth_broker_sub = sessions.user_id OR users.id::text = sessions.user_id``)
    applied unconditionally: some rows store the ``users.id`` UUID in
    ``sessions.user_id`` instead of the auth-broker sub, and the sub-only branch
    drops a large fraction of real sessions. Cast the ``users`` side, not
    ``sessions.user_id``, so a non-UUID session user id can't raise. LATERAL
    with ``LIMIT 1`` keeps a session to exactly one row even if both branches
    could match.

    Issues no S3 calls: each row's storage location is derived from its own key
    columns by the service.
    """
    params: dict[str, Any] = {
        "tenant": tenant,
        "stuck_after_minutes": stuck_after_minutes,
        "limit": limit,
        "offset": (page - 1) * limit,
    }
    where = [
        "ccr.tenant = :tenant",
        "ccr.direction = 'outbound'",
    ]

    # The STUCK drill-down is lifetime, not window-bounded, because the KPI it
    # drills into (``count_stuck``) is lifetime: nothing sweeps PROCESSING rows,
    # so the count is a historical backlog. Applying the window here as well
    # made the rows behind the number unreachable — a stuck row is by definition
    # older than ``stuck_after_minutes``, so most of them fall outside any
    # recent window the caller can ask for. Callers are told which way it went
    # by the ``window`` block on the response.
    windowed = status != "STUCK"
    if windowed:
        where.append("ccr.updated_at >= :start_dt")
        where.append("ccr.updated_at < :end_dt")
        params["start_dt"] = start_dt
        params["end_dt"] = end_dt

    if session_id:
        if len(session_id) < SESSION_ID_PREFIX_MAX_LEN:
            where.append("ccr.session_id LIKE :session_id_prefix")
            params["session_id_prefix"] = f"{session_id}%"
        else:
            where.append("ccr.session_id = :session_id")
            params["session_id"] = session_id

    if q:
        where.append(
            "(u.email_id ILIKE :q OR u.first_name ILIKE :q OR u.last_name ILIKE :q)"
        )
        params["q"] = f"%{q}%"

    if status == "STUCK":
        where.append(f"({_STUCK_SQL})")
    elif status == "NULL_STATUS":
        where.append("ccr.status IS NULL")
    elif status:
        where.append("ccr.status = :status")
        params["status"] = status

    joins = (
        "FROM crm_call_records ccr "
        "JOIN sessions s ON s.session_id = ccr.session_id "
        "LEFT JOIN LATERAL ("
        "SELECT usr.id AS user_id, usr.email_id, usr.first_name, usr.last_name, "
        "usr.provider_user_id "
        "FROM users usr "
        "WHERE (usr.auth_broker_sub = s.user_id OR usr.id::text = s.user_id) "
        "AND usr.tenant_id = (SELECT id FROM tenant_ref) "
        "LIMIT 1) u ON TRUE "
        f"WHERE {' AND '.join(where)} "
    )
    with_clause = f"WITH tenant_ref AS ({_TENANT_REF_SQL}) "
    count_sql = text(f"{with_clause}SELECT COUNT(*) {joins}")
    page_sql = text(
        f"{with_clause}"
        "SELECT ccr.session_id, s.session_type, "
        "s.created_at AS session_created_at, s.updated_at AS session_updated_at, "
        "ccr.status, ccr.direction, ccr.provider, ccr.external_call_id, "
        "ccr.call_datetime, ccr.payload_bytes, ccr.s3_bucket, "
        "ccr.request_s3_key, ccr.response_s3_key, "
        # Every crm_metadata business key is optional: the map is written partly
        # by shared code and partly by the tenant mapper, so read each with ->>
        # and treat absence as null rather than assuming presence.
        "ccr.crm_metadata ->> 'http_status' AS http_status, "
        "ccr.crm_metadata ->> 'call_type' AS call_type, "
        "ccr.crm_metadata ->> 'composite_s3_key' AS composite_s3_key, "
        "ccr.crm_metadata ->> 'payload_s3_key' AS payload_s3_key, "
        "ccr.crm_metadata ->> 'frontend_request_s3_key' AS frontend_request_s3_key, "
        "ccr.crm_metadata ->> 'response_s3_key' AS metadata_response_s3_key, "
        "ccr.crm_metadata ->> 'detailed_s3_key' AS detailed_s3_key, "
        f"({_STUCK_SQL}) AS is_stuck, "
        "u.user_id, u.email_id, u.first_name, u.last_name, "
        "u.provider_user_id AS user_provider_user_id "
        f"{joins}"
        # session_id tiebreaker: updated_at alone is not unique and Postgres
        # doesn't guarantee stable order across ties, so a tied row could drift
        # between pages.
        "ORDER BY ccr.updated_at DESC, ccr.session_id DESC "
        "LIMIT :limit OFFSET :offset"
    )

    total = int(session.execute(count_sql, params).scalar() or 0)
    rows = session.execute(page_sql, params).mappings().all()
    return [dict(row) for row in rows], total


class CrmOverviewRepository:
    """The functions above on one session."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def count_submitted(self, *args: Any, **kwargs: Any) -> int:
        return count_submitted(self._session, *args, **kwargs)

    def count_stuck(self, *args: Any, **kwargs: Any) -> int:
        return count_stuck(self._session, *args, **kwargs)

    def list_users_by_submitted(self, *args: Any, **kwargs: Any):
        return list_users_by_submitted(self._session, *args, **kwargs)

    def list_sessions(self, *args: Any, **kwargs: Any):
        return list_sessions(self._session, *args, **kwargs)
