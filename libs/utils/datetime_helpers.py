"""Pure datetime helpers for post-call forms.

SRP: normalize/combine the form's separate Call Date + Call Time into an ISO
datetime the CRM request needs. No I/O. Accepts 24h ("18:30") or 12h ("06:30 PM").
"""

from datetime import datetime

_TIME_FORMATS = ("%H:%M", "%I:%M %p", "%I:%M%p", "%H:%M:%S")


def normalize_time(value: str | None) -> str | None:
    """Parse a time string to 24h ``HH:MM``; None if empty/unparseable."""
    if not value or not value.strip():
        return None
    text = value.strip()
    for fmt in _TIME_FORMATS:
        try:
            return datetime.strptime(text, fmt).strftime("%H:%M")
        except ValueError:
            continue
    return None


def combine_date_time(date: str | None, time: str | None) -> str | None:
    """Combine an ISO date + a time into ``YYYY-MM-DDTHH:MM:SS``.

    None if no date. Missing/unparseable time defaults the clock to 00:00:00.
    """
    if not date or not str(date).strip():
        return None
    normalized = normalize_time(time)
    clock = f"{normalized}:00" if normalized else "00:00:00"
    return f"{str(date).strip()}T{clock}"
