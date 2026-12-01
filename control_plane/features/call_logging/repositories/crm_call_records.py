"""crm_call_records — system-of-record log for CRM (Crm/ExternalWriter) calls.

Two upsert primitives, mirroring the table's two directions:

- ``upsert_outbound`` — one row per (tenant, provider, session_id) for our
  Save/Submit writes. Called twice per attempt (request phase, then result phase):
  COALESCE keeps earlier non-null values and ``crm_metadata`` is JSON-merged, so the
  row always reflects the latest attempt without losing what an earlier phase set.
- ``upsert_inbound`` — one row per (tenant, provider, external_call_id) for calls
  synced back from the CRM (mirror of current state).

Byte-exact request/response bodies live in S3; this table holds pointers + the
promoted columns + the ``crm_metadata`` string map. Sync, tenant schema via
DATABASE_SCHEMA search_path.

Copied from ``libs/database/crm_call_records_repository.py``. Changes: the
functions are methods of ``CrmCallRecordRepository``, which takes the caller's
``Session``; reads use it as-is, the two upserts run in a savepoint and never
commit (a failure rolls back only that change and re-raises, as before). The
SQL is unchanged (raw ``text()``; the table's model is
``database/models/call_logging.CrmCallRecord``).
"""

import json
from typing import Any

from libs.logging.logging import get_logger
from sqlalchemy import text
from sqlalchemy.orm import Session

logger = get_logger(__name__)

# Columns a caller may set (besides the keys). Missing → NULL on insert / unchanged
# (COALESCE) on update.
_OUTBOUND_COLS = (
    "external_call_id",
    "provider_user_id",
    "status",
    "call_datetime",
    "s3_bucket",
    "request_s3_key",
    "response_s3_key",
    "payload_bytes",
)
_INBOUND_COLS = (
    "provider_user_id",
    "status",
    "call_datetime",
    "s3_bucket",
    "response_s3_key",
    "payload_bytes",
)


def _params(fields: dict, cols: tuple[str, ...]) -> dict:
    p = {c: fields.get(c) for c in cols}
    p["crm_metadata"] = json.dumps(fields.get("crm_metadata") or {}, default=str)
    return p


# Most-advanced-wins: a call's real status can be known via ANY row that shares
# its external_call_id — e.g. a rep opens the same planned call from two
# different Harness sessions, submits from one, and the other's own row (if it
# has one at all) was never touched again. No live CRM call needed; whichever
# local row is further along already reflects reality.
_STATUS_RANK = {"FAILED": 0, "PLANNED": 1, "SAVED": 2, "SUBMITTED": 3}


class CrmCallRecordRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def find_existing_call(
        self,
        session_id: str | None = None,
        external_call_id: str | None = None,
        tenant: str | None = None,
        provider: str | None = None,
        direction: str = "outbound",
    ) -> dict | None:
        """A call-log row for a session or CRM call, or None.

        Accepts EITHER key (both are columns). Used to answer "does this session
        already have a CRM call?" — a row with a non-null ``external_call_id`` means
        the call exists in the CRM (a successful save/submit landed). ``session_id``
        matches take precedence when both are given. ``direction`` defaults to
        ``"outbound"`` (our own save/submit writes); pass ``"inbound"`` to look up a
        call synced/backfilled from the CRM instead (e.g. a rep-confirmed scheduled
        call, keyed only by ``external_call_id`` — no ``session_id``).
        """
        if not session_id and not external_call_id:
            return None
        if direction not in ("outbound", "inbound"):
            raise ValueError(f"invalid direction: {direction!r}")
        where = ["direction = :direction"]
        params: dict[str, Any] = {"direction": direction}
        if session_id:
            where.append("session_id = :session_id")
            params["session_id"] = session_id
        if external_call_id:
            where.append("external_call_id = :external_call_id")
            params["external_call_id"] = external_call_id
        if tenant:
            where.append("tenant = :tenant")
            params["tenant"] = tenant
        if provider:
            where.append("provider = :provider")
            params["provider"] = provider
        # OR the two identity predicates (either matches); AND the scope filters.
        identity = " OR ".join(
            p for p in where[1:] if p.startswith(("session_id", "external_call_id"))
        )
        scope = [
            p for p in where if not p.startswith(("session_id", "external_call_id"))
        ]
        sql = text(
            f"SELECT id, tenant, provider, session_id, external_call_id, status, "
            f"       call_datetime, crm_metadata, updated_at "
            f"FROM crm_call_records "
            f"WHERE ({identity}) AND {' AND '.join(scope)} "
            f"ORDER BY (external_call_id IS NOT NULL) DESC, updated_at DESC LIMIT 1"
        )
        session = self._session
        row = session.execute(sql, params).mappings().first()
        return dict(row) if row else None

    def find_external_call_ids_for_sessions(
        self, tenant: str, session_ids: list[str], provider: str | None = None
    ) -> dict[str, str]:
        """Batched lookup: for each session_id, its OWN outbound external_call_id
        (i.e. it actually logged/submitted a call) — one query for every session
        instead of one query per session (avoids N+1 on a post-call session list
        of up to hundreds of sessions). Returns ``{session_id: external_call_id}``,
        omitting sessions with no outbound row or a null external_call_id."""
        ids = [i for i in dict.fromkeys(session_ids) if i]
        if not ids:
            return {}
        where = [
            "tenant = :tenant",
            "session_id = ANY(:ids)",
            "direction = 'outbound'",
            "external_call_id IS NOT NULL",
        ]
        params: dict[str, Any] = {"tenant": tenant, "ids": ids}
        if provider:
            where.append("provider = :provider")
            params["provider"] = provider
        sql = text(
            "SELECT session_id, external_call_id FROM crm_call_records "
            f"WHERE {' AND '.join(where)}"
        )
        session = self._session
        rows = session.execute(sql, params).all()
        return {session_id: external_call_id for session_id, external_call_id in rows}

    def find_outbound_records_for_sessions(
        self, tenant: str, session_ids: list[str], provider: str | None = None
    ) -> dict[str, dict]:
        """Batched lookup: for each session_id, its OWN outbound row's
        ``external_call_id``/``status``/``updated_at`` — one query for every
        session instead of one per session. Used by the iConnect call-history API
        to derive per-session CRM state without N+1 queries. Returns
        ``{session_id: {external_call_id, status, updated_at}}``, omitting
        sessions with no outbound row at all (never submitted/saved to CRM)."""
        ids = [i for i in dict.fromkeys(session_ids) if i]
        if not ids:
            return {}
        where = [
            "tenant = :tenant",
            "session_id = ANY(:ids)",
            "direction = 'outbound'",
        ]
        params: dict[str, Any] = {"tenant": tenant, "ids": ids}
        if provider:
            where.append("provider = :provider")
            params["provider"] = provider
        sql = text(
            "SELECT session_id, external_call_id, status, updated_at "
            "FROM crm_call_records "
            f"WHERE {' AND '.join(where)}"
        )
        session = self._session
        rows = session.execute(sql, params).mappings().all()
        return {
            row["session_id"]: {
                "external_call_id": row["external_call_id"],
                "status": row["status"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        }

    def find_best_status_by_external_call_id(
        self, tenant: str, external_call_id: str, provider: str | None = None
    ) -> str | None:
        """The most-advanced status among ALL rows (any session_id, any direction)
        sharing ``external_call_id`` — None if no row has one."""
        if not external_call_id:
            return None
        where = ["tenant = :tenant", "external_call_id = :external_call_id"]
        params: dict[str, Any] = {
            "tenant": tenant,
            "external_call_id": external_call_id,
        }
        if provider:
            where.append("provider = :provider")
            params["provider"] = provider
        sql = text(
            f"SELECT status FROM crm_call_records WHERE {' AND '.join(where)} "
            f"AND status IS NOT NULL"
        )
        session = self._session
        statuses = [row[0] for row in session.execute(sql, params).all()]
        if not statuses:
            return None
        return max(statuses, key=lambda s: _STATUS_RANK.get(s, -1))

    def find_logging_session_for_external_call_id(
        self, tenant: str, external_call_id: str, provider: str | None = None
    ) -> dict | None:
        """The session that actually logged/finalized ``external_call_id`` — the
        OUTBOUND row (this is what "logged" means: our own save/submit write) with
        the most-advanced status, or None if no session has ever submitted this
        call. Used to flag "this call was already logged from session X" when a
        DIFFERENT session shares the same external_call_id (e.g. the rep re-opened
        the same planned call from a second Harness session)."""
        if not external_call_id:
            return None
        where = [
            "tenant = :tenant",
            "external_call_id = :external_call_id",
            "direction = 'outbound'",
            "session_id IS NOT NULL",
        ]
        params: dict[str, Any] = {
            "tenant": tenant,
            "external_call_id": external_call_id,
        }
        if provider:
            where.append("provider = :provider")
            params["provider"] = provider
        sql = text(
            f"SELECT session_id, status FROM crm_call_records WHERE {' AND '.join(where)}"
        )
        session = self._session
        rows = session.execute(sql, params).all()
        if not rows:
            return None
        best = max(rows, key=lambda r: _STATUS_RANK.get(r[1], -1))
        return {"session_id": best[0], "status": best[1]}

    def find_logging_sessions_for_external_call_ids(
        self, tenant: str, external_call_ids: list[str], provider: str | None = None
    ) -> dict[str, dict]:
        """Batched ``find_logging_session_for_external_call_id`` — one query for
        every id instead of one query per id (avoids N+1 on a calendar view with
        dozens of events). Returns ``{external_call_id: {session_id, status}}``,
        omitting ids with no logging session."""
        ids = [i for i in dict.fromkeys(external_call_ids) if i]
        if not ids:
            return {}
        where = [
            "tenant = :tenant",
            "external_call_id = ANY(:ids)",
            "direction = 'outbound'",
            "session_id IS NOT NULL",
        ]
        params: dict[str, Any] = {"tenant": tenant, "ids": ids}
        if provider:
            where.append("provider = :provider")
            params["provider"] = provider
        sql = text(
            "SELECT external_call_id, session_id, status FROM crm_call_records "
            f"WHERE {' AND '.join(where)}"
        )
        session = self._session
        rows = session.execute(sql, params).all()
        best_by_call_id: dict[str, dict] = {}
        for call_id, session_id, status in rows:
            current = best_by_call_id.get(call_id)
            if current is None or _STATUS_RANK.get(status, -1) > _STATUS_RANK.get(
                current["status"], -1
            ):
                best_by_call_id[call_id] = {"session_id": session_id, "status": status}
        return best_by_call_id

    def upsert_outbound(
        self, tenant: str, provider: str, session_id: str, fields: dict[str, Any]
    ) -> str | None:
        """Insert-or-update the session's outbound row; returns its id."""
        params = {"tenant": tenant, "provider": provider, "session_id": session_id}
        params.update(_params(fields, _OUTBOUND_COLS))
        set_clause = ", ".join(
            f"{c} = COALESCE(EXCLUDED.{c}, crm_call_records.{c})"
            for c in _OUTBOUND_COLS
        )
        sql = text(
            f"""
            INSERT INTO crm_call_records
                (tenant, provider, direction, session_id, {", ".join(_OUTBOUND_COLS)},
                 crm_metadata)
            VALUES
                (:tenant, :provider, 'outbound', :session_id,
                 {", ".join(":" + c for c in _OUTBOUND_COLS)},
                 CAST(:crm_metadata AS jsonb))
            ON CONFLICT (tenant, provider, session_id)
                WHERE session_id IS NOT NULL AND direction = 'outbound'
            DO UPDATE SET
                {set_clause},
                crm_metadata = crm_call_records.crm_metadata || EXCLUDED.crm_metadata,
                updated_at = now()
            RETURNING id
            """
        )
        with self._session.begin_nested():
            row_id = self._session.execute(sql, params).scalar()
        return str(row_id) if row_id else None

    def upsert_inbound(
        self, tenant: str, provider: str, external_call_id: str, fields: dict[str, Any]
    ) -> str | None:
        """Insert-or-update the inbound (synced) row for a CRM call; returns its id."""
        params = {
            "tenant": tenant,
            "provider": provider,
            "external_call_id": external_call_id,
        }
        params.update(_params(fields, _INBOUND_COLS))
        set_clause = ", ".join(
            f"{c} = COALESCE(EXCLUDED.{c}, crm_call_records.{c})" for c in _INBOUND_COLS
        )
        sql = text(
            f"""
            INSERT INTO crm_call_records
                (tenant, provider, direction, external_call_id, {", ".join(_INBOUND_COLS)},
                 crm_metadata, synced_at)
            VALUES
                (:tenant, :provider, 'inbound', :external_call_id,
                 {", ".join(":" + c for c in _INBOUND_COLS)},
                 CAST(:crm_metadata AS jsonb), now())
            ON CONFLICT (tenant, provider, external_call_id)
                WHERE external_call_id IS NOT NULL AND direction = 'inbound'
            DO UPDATE SET
                {set_clause},
                crm_metadata = crm_call_records.crm_metadata || EXCLUDED.crm_metadata,
                synced_at = now(),
                updated_at = now()
            RETURNING id
            """
        )
        with self._session.begin_nested():
            row_id = self._session.execute(sql, params).scalar()
        return str(row_id) if row_id else None
