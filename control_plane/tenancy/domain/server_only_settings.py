"""``tenant_settings`` keys that only server-side code may read, and the
filter that keeps them out of anything sent to a client."""

from __future__ import annotations

from typing import Any

# Salted hash of the shared internal-route password.
ACCESS_PASSWORD_KEY = "access_password"
# Keys read only by server-side code. Never sent to a client: the batched
# settings read drops them, and strip_server_only_settings removes them from a
# settings payload.
SERVER_ONLY_SETTING_KEYS = frozenset({ACCESS_PASSWORD_KEY})


def strip_server_only_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """``settings`` without any server-only key, at the top level or under
    ``feature_flags``. Returns the same dict when there is nothing to strip."""
    flags = settings.get("feature_flags")
    top_hit = SERVER_ONLY_SETTING_KEYS & settings.keys()
    flag_hit = isinstance(flags, dict) and SERVER_ONLY_SETTING_KEYS & flags.keys()
    if not top_hit and not flag_hit:
        return settings
    out = {k: v for k, v in settings.items() if k not in SERVER_ONLY_SETTING_KEYS}
    if flag_hit:
        out["feature_flags"] = {
            k: v for k, v in flags.items() if k not in SERVER_ONLY_SETTING_KEYS
        }
    return out
