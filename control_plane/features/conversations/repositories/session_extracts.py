"""``session_extracts`` — per-session structured extract of a post-call conversation.

Copied from ``libs/database/session_extracts_repository.py``. One row per
session (1:1 with sessions.session_id). ``payload`` is freeform JSONB
(conventionally call / hcps[] / products[] / summary). ``upsert`` replaces the
payload with the latest extract; ``get_by_session_id`` returns the row for
readers (e.g. the v2 CRM form prefill).

Changes: functions became methods of ``SessionExtractsRepository``, which is
given the caller's ``Session``. The upsert runs in a savepoint and never
commits; the caller's ``transaction()`` commits. The raw SQL is unchanged.
"""

import json
from typing import Any

from libs.logging.logging import get_logger
from sqlalchemy import text
from sqlalchemy.orm import Session

logger = get_logger(__name__)


class SessionExtractsRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def upsert(
        self,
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
        with self._session.begin_nested():
            row_id = self._session.execute(sql, params).scalar()
        return str(row_id) if row_id else None

    def get_by_session_id(self, session_id: str) -> dict | None:
        """The extract row for a session (with its payload), or None."""
        sql = text(
            "SELECT id, session_id, user_id, provider_user_id, tenant_id, payload, "
            "       created_at, updated_at "
            "FROM session_extracts WHERE session_id = :session_id"
        )
        row = self._session.execute(sql, {"session_id": session_id}).mappings().first()
        return dict(row) if row else None
