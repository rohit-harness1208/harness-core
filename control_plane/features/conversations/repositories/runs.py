"""Read and write ``runs`` rows (PostgreSQL).

Copied from ``libs/database/run_repository.py``. Each method gives the same
answer as the old function of the same name (API-shaped camelCase dicts).

Changes: functions became methods of ``RunRepository``, which is given the
caller's ``Session``. Writes run in a savepoint and never commit; the caller's
``transaction()`` commits. A failed write rolls back only its savepoint and
returns False, as before. The model comes from
``control_plane.database.models.conversations``.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from control_plane.database.models.conversations import Run as RunModel


def _datetime_to_ms(dt: datetime | None) -> int | None:
    """Convert timezone-aware datetime to milliseconds since epoch. Returns None if dt is None."""
    if dt is None:
        return None
    t = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return int(t.timestamp() * 1000)


def _ms_to_datetime(ms: int | None) -> datetime | None:
    """Convert milliseconds since epoch to UTC datetime. Returns None if ms is None."""
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


def _run_to_api_dict(row: RunModel) -> dict[str, Any]:
    """Map Run model to API-shaped dict (camelCase)."""
    return {
        "runId": row.run_id,
        "sessionId": row.session_id,
        "userId": row.user_id,
        "createdAt": _datetime_to_ms(row.created_at),
        "updatedAt": _datetime_to_ms(row.updated_at),
        "version": row.version or 1,
        "status": row.status,
        "externalVoiceToolCallId": row.external_voice_tool_call_id,
        "sessionDuration": _decimal_to_float(row.session_duration),
        "data": row.data,
        "deviceMetadata": row.device_metadata,
    }


def _decimal_to_float(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, Decimal):
        return float(x)
    return x


def _json_safe(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Decimal):
        return float(obj) if obj % 1 else int(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _dynamodb_item_to_run_kwargs(item: dict[str, Any]) -> dict[str, Any] | None:
    """Build Run model kwargs from DynamoDB item (camelCase). Returns None if missing runId."""
    run_id = (item.get("runId") or "").strip()[:255]
    if not run_id:
        return None
    session_id = (item.get("sessionId") or "").strip()[:255]
    if not session_id:
        pk = item.get("sessionId_runId")
        if isinstance(pk, str) and "#" in pk:
            session_id = pk.split("#", 1)[0].strip()[:255]
    if not session_id:
        return None

    def _get(key: str, *alts: str) -> Any:
        v = item.get(key)
        for alt in alts:
            if v is not None:
                break
            v = item.get(alt)
        return v

    def _to_int(x: Any) -> int | None:
        if x is None:
            return None
        try:
            return int(x)
        except (TypeError, ValueError):
            return None

    def _to_float(x: Any) -> float | None:
        if x is None:
            return None
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    def _str(x: Any, max_len: int = 255) -> str | None:
        if x is None:
            return None
        s = str(x).strip()
        return s[:max_len] if s else None

    out: dict[str, Any] = {
        "session_id": session_id,
        "run_id": run_id,
        "user_id": _str(_get("userId"), 255),
        "version": _to_int(_get("version")) or 1,
        "status": _str(_get("status"), 50),
        "external_voice_tool_call_id": _str(_get("externalVoiceToolCallId"), 255),
        "session_duration": _to_float(_get("sessionDuration")),
        "data": _json_safe(_get("data")),
        "device_metadata": _json_safe(_get("deviceMetadata")),
    }
    ca = _ms_to_datetime(_to_int(_get("createdAt")))
    ua = _ms_to_datetime(_to_int(_get("updatedAt")))
    if ca is not None:
        out["created_at"] = ca
    if ua is not None:
        out["updated_at"] = ua
    return out


class RunRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def get_by_session_id_and_run_id(
        self, session_id: str, run_id: str
    ) -> dict[str, Any] | None:
        """Return run by (session_id, run_id) as API-shaped dict, or None."""
        if not session_id or not run_id:
            return None
        row = (
            self._session.query(RunModel)
            .filter(
                RunModel.session_id == session_id,
                RunModel.run_id == run_id,
            )
            .first()
        )
        if not row:
            return None
        return _run_to_api_dict(row)

    def list_by_session_id(self, session_id: str) -> list[dict[str, Any]]:
        """List runs for session_id, ordered by created_at asc (chronological)."""
        if not session_id:
            return []
        q = (
            select(RunModel)
            .where(RunModel.session_id == session_id)
            .order_by(RunModel.created_at.asc().nulls_last())
        )
        result = self._session.execute(q)
        rows = result.scalars().all()
        return [_run_to_api_dict(r) for r in rows]

    def list_runs_created_in_range(
        self,
        since_ms: int,
        until_ms: int,
        user_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """List runs with created_at in [since_ms, until_ms] (ms since epoch), optional user_ids filter. For daily_run_categorizer."""
        since_dt = datetime.fromtimestamp(since_ms / 1000.0, tz=timezone.utc)
        until_dt = datetime.fromtimestamp(until_ms / 1000.0, tz=timezone.utc)
        q = select(RunModel).where(
            RunModel.created_at >= since_dt,
            RunModel.created_at <= until_dt,
        )
        if user_ids:
            q = q.where(RunModel.user_id.in_(user_ids))
        q = q.order_by(RunModel.created_at.asc())
        result = self._session.execute(q)
        rows = result.scalars().all()
        return [_run_to_api_dict(r) for r in rows]

    def list_all_runs(self, limit: int = 50000) -> list[dict[str, Any]]:
        """List runs for analytics, ordered by created_at desc. Limited by limit."""
        q = (
            select(RunModel)
            .order_by(RunModel.created_at.desc().nulls_last())
            .limit(limit)
        )
        result = self._session.execute(q)
        rows = result.scalars().all()
        return [_run_to_api_dict(r) for r in rows]

    def count_by_session_id(self, session_id: str) -> int:
        """Count runs for session_id."""
        if not session_id:
            return 0
        return (
            self._session.query(RunModel)
            .filter(RunModel.session_id == session_id)
            .count()
        )

    def upsert_run_from_dynamodb_item(self, item: dict[str, Any]) -> bool:
        """Create or update run in PG from DynamoDB-shaped item. Returns True on success."""
        kwargs = _dynamodb_item_to_run_kwargs(item)
        if not kwargs:
            return False
        db = self._session
        try:
            with db.begin_nested():
                existing = (
                    db.query(RunModel)
                    .filter(
                        RunModel.session_id == kwargs["session_id"],
                        RunModel.run_id == kwargs["run_id"],
                    )
                    .first()
                )
                if existing:
                    for k, v in kwargs.items():
                        setattr(existing, k, v)
                else:
                    db.add(RunModel(**kwargs))
            return True
        except Exception:
            return False

    async def save_voice_call_run(
        self,
        session_id: str,
        call_id: str,
        run_id: Optional[str],
        messages: List[Dict],
        user_id: Optional[str] = None,
        voice_session_start_time: Optional[int] = None,
        session_type: str = "voice",
        session_duration: Optional[float] = None,
        plaintext_transcript: Optional[str] = None,
    ) -> None:
        """Build a run record from a completed voice call and persist it to PostgreSQL.

        Persists even when ``messages`` is empty (a call started and ended before
        any turn happened) — the frontend's post-call polling waits on this
        session having at least one Run row (``hasConversationEvents``); silently
        skipping the save here left that poll with nothing to ever find, running
        all the way to its 15-minute timeout instead of resolving in one cycle.
        """
        from libs.commons.utils.convert_floats_to_decimal import (
            convert_floats_to_decimal,
        )

        current_time = int(datetime.now(timezone.utc).timestamp() * 1000)
        run_id = run_id or str(uuid.uuid4())
        partition_key = f"{session_id}#{run_id}"

        dynamodb_messages = convert_floats_to_decimal(messages)

        first_human_msg = next((m for m in messages if m.get("type") == "human"), None)
        # No human turn at all (the empty-call case eoc_processor._persist_empty_run
        # handles, or any other run that never got a rep message) — "no
        # conversation" is a clearer rep-facing summary than the old generic
        # "Voice call conversation run" placeholder.
        summary = "No conversation took place during this call."
        if first_human_msg:
            content = first_human_msg.get("data", {}).get("content", "")
            if content:
                summary = f"User message: {content[:50]}..."

        run_data: Dict[str, Any] = {
            "messages": dynamodb_messages,
            "status": "completed",
            "run_type": session_type,
            "call_id": call_id,
            "summary_upto_this_run": summary,
        }
        if plaintext_transcript:
            run_data["plaintext_transcript"] = plaintext_transcript

        item: Dict[str, Any] = {
            "sessionId_runId": partition_key,
            "runId": run_id,
            "sessionId": session_id,
            "entityType": "RUN",
            "data": run_data,
            "createdAt": voice_session_start_time,
            "updatedAt": current_time,
            "version": 1,
            "status": "completed",
        }

        if session_duration is not None:
            item["sessionDuration"] = convert_floats_to_decimal(session_duration)
        if user_id:
            item["userId"] = user_id

        self.upsert_run_from_dynamodb_item(item)

    def update(self, session_id: str, run_id: str, **kwargs: Any) -> bool:
        """Update run by (session_id, run_id) with given fields. Returns True on success."""
        if not session_id or not run_id:
            return False
        allowed = {
            "user_id",
            "created_at",
            "updated_at",
            "version",
            "status",
            "external_voice_tool_call_id",
            "session_duration",
            "data",
            "device_metadata",
        }
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return True
        # Convert ms (int) to datetime for created_at/updated_at
        for key in ("created_at", "updated_at"):
            if (
                key in updates
                and updates[key] is not None
                and isinstance(updates[key], int)
            ):
                updates[key] = _ms_to_datetime(updates[key])
        db = self._session
        try:
            with db.begin_nested():
                row = (
                    db.query(RunModel)
                    .filter(
                        RunModel.session_id == session_id,
                        RunModel.run_id == run_id,
                    )
                    .first()
                )
                if not row:
                    return False
                for k, v in updates.items():
                    setattr(row, k, v)
            return True
        except Exception:
            return False
