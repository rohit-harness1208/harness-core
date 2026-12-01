"""Validate the rep's origin coordinates from chat/voice session metadata.

Copied from ``libs/commons/device_location.py`` (``coerce_coordinate`` and
``coerce_lat_lng``; the header parser lives in ``control_plane.api``, which
imports these). Changes: ``coords_from_metadata`` reads a session metadata dict
(was the agent's ``_coords_from_session_metadata`` and a client pack's voice
``_location_from_metadata``, which did the same).
"""

from __future__ import annotations

import math
from typing import Any, Optional

_LAT_MIN, _LAT_MAX = -90.0, 90.0
_LNG_MIN, _LNG_MAX = -180.0, 180.0


def coerce_coordinate(value: Any, lo: float, hi: float) -> Optional[float]:
    """Coerce any lat/lng value to a finite, bounded float, or ``None``.

    Accepts strings (from headers) *and* numbers (from chat/voice session
    metadata). Tolerant by design: absent (``None``), blank, non-numeric,
    ``NaN``/``±inf``, or out-of-range values all collapse to ``None`` rather than
    raising. This is the SINGLE origin-coordinate validator shared by the header
    (REST) and session-metadata (chat/voice) paths, so both reject the same
    malformed inputs.
    """
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):  # rejects NaN and ±inf
        return None
    if not (lo <= parsed <= hi):
        return None
    return parsed


def coerce_lat_lng(
    latitude: Any, longitude: Any
) -> tuple[Optional[float], Optional[float]]:
    """Validate a ``(latitude, longitude)`` pair against their ranges,
    independently — a valid latitude with a bad longitude yields ``(lat, None)``.
    Shared by every origin path (REST headers + chat/voice metadata)."""
    return (
        coerce_coordinate(latitude, _LAT_MIN, _LAT_MAX),
        coerce_coordinate(longitude, _LNG_MIN, _LNG_MAX),
    )


def coords_from_metadata(metadata: Any) -> tuple[Optional[float], Optional[float]]:
    """Read the rep's origin from chat/voice session metadata.

    The FE sends the device/map location in ``options.metadata`` (the same
    channel as ``tamUserId``); accept either ``latitude``/``longitude`` or the
    short ``lat``/``lng`` aliases. Returns ``(None, None)`` when absent so the
    tool falls back to its "share your location or name a place" text response.
    Tolerates a non-dict ``metadata`` (returns ``(None, None)``) so a malformed
    session payload degrades gracefully instead of raising mid tool-injection.
    """
    md = metadata if isinstance(metadata, dict) else {}
    return coerce_lat_lng(
        md.get("latitude", md.get("lat")),
        md.get("longitude", md.get("lng")),
    )


__all__ = ["coerce_coordinate", "coerce_lat_lng", "coords_from_metadata"]
