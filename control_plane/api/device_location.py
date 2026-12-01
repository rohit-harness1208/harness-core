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
* :func:`coerce_lat_lng` — the same validation for a ``(latitude, longitude)``
  pair from chat/voice session metadata.

Copied from ``libs/commons/device_location.py``. Changes: the FastAPI
dependency ``device_location`` (and the ``fastapi`` import) is not copied;
``coerce_coordinate`` / ``coerce_lat_lng`` live in the agent harness
(``control_plane.agent.tools.location``, shared with the chat and voice tools)
and are imported from there.
"""

from __future__ import annotations

from typing import Any, Optional

from control_plane.agent.tools.location import coerce_lat_lng

#: Exact header names the frontend sends (case-insensitive on the wire; HTTP
#: header lookups are case-insensitive, so these are matched accordingly).
LATITUDE_HEADER = "X-Device-Latitude"
LONGITUDE_HEADER = "X-Device-Longitude"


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


__all__ = [
    "LATITUDE_HEADER",
    "LONGITUDE_HEADER",
    "coerce_lat_lng",
    "device_location_from_headers",
]
