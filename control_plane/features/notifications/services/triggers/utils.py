"""Copied from ``processors/notification_trigger_processors/utils.py``; unchanged apart from imports."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo


def ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def resolve_timezone(timezone_name: str) -> ZoneInfo:
    return ZoneInfo(timezone_name or "UTC")


def window_for_cadence(
    fired_at: datetime,
    timezone_name: str,
    cadence: str,
) -> tuple[datetime, datetime]:
    timezone = resolve_timezone(timezone_name)
    local_fired_at = ensure_utc(fired_at).astimezone(timezone)

    cadence_key = cadence.strip().lower()
    if cadence_key == "minute":
        start_local = local_fired_at.replace(second=0, microsecond=0)
        end_local = start_local + timedelta(minutes=1)
    elif cadence_key == "hour":
        start_local = local_fired_at.replace(minute=0, second=0, microsecond=0)
        end_local = start_local + timedelta(hours=1)
    elif cadence_key == "day":
        start_local = datetime.combine(local_fired_at.date(), time.min, timezone)
        end_local = start_local + timedelta(days=1)
    else:
        start_date = local_fired_at.date() - timedelta(days=local_fired_at.weekday())
        end_date = start_date + timedelta(days=7)
        start_local = datetime.combine(start_date, time.min, timezone)
        end_local = datetime.combine(end_date, time.min, timezone)

    return start_local.astimezone(UTC), end_local.astimezone(UTC)


def business_day_cutoff(
    fired_at: datetime,
    timezone_name: str,
    inactive_days: int,
) -> datetime:
    timezone = resolve_timezone(timezone_name)
    local_fired_at = ensure_utc(fired_at).astimezone(timezone)
    remaining_days = max(inactive_days, 1)
    cursor = local_fired_at.date() - timedelta(days=1)
    business_days: list[date] = []

    while len(business_days) < remaining_days:
        if cursor.weekday() < 5:
            business_days.append(cursor)
        cursor -= timedelta(days=1)

    cutoff_local = datetime.combine(business_days[-1], time.min, timezone)
    return cutoff_local.astimezone(UTC)


def build_trigger_references(
    base: dict[str, Any],
    *,
    schedule_id: str,
    trigger_type: str,
    fired_at: datetime,
    dedupe_key: str,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    references = dict(base)
    references.update(
        {
            "trigger_schedule_id": schedule_id,
            "trigger_type": trigger_type,
            "trigger_fired_at": fired_at.isoformat(),
            "dedupe_key": dedupe_key,
        }
    )
    if extras:
        references.update(extras)
    return references
