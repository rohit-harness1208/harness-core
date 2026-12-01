from datetime import date, datetime, time, timedelta, timezone


def utc_day_window(start_date: date, end_date: date) -> tuple[datetime, datetime, int]:
    """Return a half-open UTC ``[start, end)`` window covering whole days.

    ``end_date`` is inclusive: the window ends at midnight UTC after it.
    Returns ``(start_dt, end_dt, day_count)``.
    """
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date.")

    start_dt = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
    end_dt = datetime.combine(
        end_date + timedelta(days=1), time.min, tzinfo=timezone.utc
    )
    day_count = (end_date - start_date).days + 1
    return start_dt, end_dt, day_count
