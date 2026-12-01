"""session_extracts — per-session structured extract of a post-call conversation.

One row per session (1:1 with sessions.session_id). ``payload`` is freeform JSONB
(conventionally call / hcps[] / products[] / summary). ``upsert`` replaces the
payload with the latest extract; ``get_by_session_id`` returns the row for readers
(e.g. the v2 CRM form prefill). Sync (SyncSessionLocal, tenant schema via
DATABASE_SCHEMA search_path) — same pattern as the other repositories.
"""

import json
from typing import Any

from sqlalchemy import text

from libs.database.sync_session import SyncSessionLocal
from libs.logging.logging import get_logger

logger = get_logger(__name__)


def upsert(
    session_id: str,
    payload: dict[str, Any],
    user_id: str | None = None,
    provider_user_id: str | None = None,
    tenant_id: str | None = None,
) -> str | None:
    """Insert-or-replace the extract for a session; returns its id.

    ``payload`` replaces the stored one (latest extract wins). Scope columns
    (user_id / provider_user_id / tenant_id) are COALESCE-updated so a later extract
    that omits them doesn't wipe what an earlier one set.
    """
    sql = text(
        """
        INSERT INTO session_extracts
            (session_id, user_id, provider_user_id, tenant_id, payload)
        VALUES
            (:session_id, :user_id, :provider_user_id, :tenant_id,
             CAST(:payload AS jsonb))
        ON CONFLICT (session_id) DO UPDATE SET
            user_id = COALESCE(EXCLUDED.user_id, session_extracts.user_id),
            provider_user_id = COALESCE(
                EXCLUDED.provider_user_id, session_extracts.provider_user_id),
            tenant_id = COALESCE(EXCLUDED.tenant_id, session_extracts.tenant_id),
            payload = EXCLUDED.payload,
            updated_at = now()
        RETURNING id
        """
    )
    params = {
        "session_id": session_id,
        "user_id": user_id,
        "provider_user_id": provider_user_id,
        "tenant_id": tenant_id,
        "payload": json.dumps(payload or {}, default=str),
    }
    session = SyncSessionLocal()
    try:
        row_id = session.execute(sql, params).scalar()
        session.commit()
        return str(row_id) if row_id else None
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_by_session_id(session_id: str) -> dict | None:
    """The extract row for a session (with its payload), or None."""
    sql = text(
        "SELECT id, session_id, user_id, provider_user_id, tenant_id, payload, "
        "       created_at, updated_at "
        "FROM session_extracts WHERE session_id = :session_id"
    )
    session = SyncSessionLocal()
    try:
        row = session.execute(sql, {"session_id": session_id}).mappings().first()
        return dict(row) if row else None
    finally:
        session.close()
