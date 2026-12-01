"""Device-location extraction from request headers.

The frontend sends the caller's device location on every request as two
optional headers:

* ``X-Device-Latitude`` — decimal degrees, ``[-90, 90]``
* ``X-Device-Longitude`` — decimal degrees, ``[-180, 180]``

Both headers are **optional**. This module never raises on a missing or
malformed header — it returns ``None`` for any value that is absent, non-numeric
or out of range. Endpoints decide whether a *missing* origin is an error (e.g.
the territory routes 422 when neither the headers nor their deprecated
query/body fallback supplies a location).

Two entry points are exposed:

* :func:`device_location_from_headers` — a plain parser over any
  mapping/headers object (unit-testable, framework-agnostic);
* :func:`device_location` — a FastAPI dependency that applies the parser to
  ``request.headers``.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from fastapi import Request

#: Exact header names the frontend sends (case-insensitive on the wire; HTTP
#: header lookups are case-insensitive, so these are matched accordingly).
LATITUDE_HEADER = "X-Device-Latitude"
LONGITUDE_HEADER = "X-Device-Longitude"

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


def device_location_from_headers(
    headers: Any,
) -> tuple[Optional[float], Optional[float]]:
    """Extract ``(latitude, longitude)`` from a headers mapping.

    ``headers`` is any object with a ``.get(name)`` accessor (e.g. Starlette's
    case-insensitive ``Headers``, a plain ``dict``). Each value is parsed and
    range-checked independently — a valid latitude with a malformed longitude
    yields ``(lat, None)``. Absent/malformed/out-of-range → ``None`` for that
    coordinate.
    """
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return (None, None)
    return coerce_lat_lng(getter(LATITUDE_HEADER), getter(LONGITUDE_HEADER))


def device_location(request: Request) -> tuple[Optional[float], Optional[float]]:
    """FastAPI dependency: device location from the incoming request headers.

    Never declares the headers as required, so a missing header does not
    auto-422 — that decision is left to the endpoint.
    """
    return device_location_from_headers(request.headers)
