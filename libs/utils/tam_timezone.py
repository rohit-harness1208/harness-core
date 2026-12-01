"""Shared TAM timezone and prompt date helpers."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

DEFAULT_TIMEZONE = "America/New_York"

REGIONS_TIMEZONES = {
    "ALABAMA - FLORIDA PANHANDLE": ["America/Chicago"],
    "ARIZONA - NEW MEXICO": ["America/Phoenix"],
    "ARKANSAS-LOUISIANA-MISSISSIPPI": ["America/Chicago"],
    "CALIFORNIA NORTH": ["America/Los_Angeles"],
    "CALIFORNIA SOUTH - HAWAII": ["America/Los_Angeles"],
    "CHICAGO": ["America/Chicago"],
    "EASTERN NEW ENGLAND": [DEFAULT_TIMEZONE],
    "EASTERN WASHINGTON AND OREGON - IDAHO - MONTANA": ["America/Los_Angeles"],
    "FIELD MEDICAL TEAM": [DEFAULT_TIMEZONE],
    "FLORIDA - PUERTO RICO": [DEFAULT_TIMEZONE],
    "GEORGIA": [DEFAULT_TIMEZONE],
    "INDIANA - ILLINOIS": ["America/Chicago"],
    "KANSAS - MISSOURI": ["America/Chicago"],
    "KENTUCKY - WESTERN WEST VIRGINIA AND TENNESSEE": [DEFAULT_TIMEZONE],
    "MICHIGAN": [DEFAULT_TIMEZONE],
    "NEVADA - UTAH - COLORADO": ["America/Denver"],
    "NEW YORK METRO": [DEFAULT_TIMEZONE],
    "NORTH CAROLINA - SOUTH CAROLINA": [DEFAULT_TIMEZONE],
    "NORTH DAKOTA - MINNESOTA": ["America/Chicago"],
    "NORTH TEXAS - OKLAHOMA": ["America/Chicago"],
    "OHIO": [DEFAULT_TIMEZONE],
    "PENNSYLVANIA": [DEFAULT_TIMEZONE],
    "SEATTLE - ALASKA": ["America/Los_Angeles"],
    "SOUTH DAKOTA - NEBRASKA - IOWA": ["America/Chicago"],
    "SOUTH TEXAS": ["America/Chicago"],
    "THOUGHT LEADER SERVICES": [DEFAULT_TIMEZONE],
    "UPSTATE NEW YORK": [DEFAULT_TIMEZONE],
    "VIRGINIA": [DEFAULT_TIMEZONE],
    "WASHINGTON DC - BALTIMORE": [DEFAULT_TIMEZONE],
    "WESTERN NEW ENGLAND": [DEFAULT_TIMEZONE],
    "WESTERN OREGON": ["America/Los_Angeles"],
    "WISCONSIN": ["America/Chicago"],
}


def _normalize_ecosystem_name(ecosystem_name: str | None) -> str:
    return str(ecosystem_name or "").strip().upper()


def get_tam_timezone(
    tam_user_id: str | None = None,
    *,
    persona: str | None = None,
    data_path: Path | None = None,
) -> str:
    """Get field-user timezone from the DB-backed ecosystem name."""
    del data_path
    if not tam_user_id:
        return DEFAULT_TIMEZONE
    try:
        from libs.structured_data.queries import get_first_ecosystem_name

        ecosystem_name = get_first_ecosystem_name(tam_user_id, persona=persona)
        if ecosystem_name:
            normalized_ecosystem = _normalize_ecosystem_name(ecosystem_name)
            return REGIONS_TIMEZONES.get(normalized_ecosystem, [DEFAULT_TIMEZONE])[0]
    except Exception:
        pass

    return DEFAULT_TIMEZONE


def _get_current_datetime(timezone_str: str) -> datetime:
    try:
        return datetime.now(ZoneInfo(timezone_str))
    except Exception:
        return datetime.now(ZoneInfo(DEFAULT_TIMEZONE))


def get_prompt_date(timezone_str: str) -> str:
    return _get_current_datetime(timezone_str).strftime("%Y-%m-%d")


def get_prompt_datetime_values(timezone_str: str) -> tuple[str, str, str, str]:
    current_datetime = _get_current_datetime(timezone_str)
    return (
        current_datetime.strftime("%Y-%m-%d"),
        current_datetime.strftime("%B %d, %Y"),
        current_datetime.strftime("%I:%M %p"),
        current_datetime.strftime("%A"),
    )
