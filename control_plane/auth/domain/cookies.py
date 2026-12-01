"""The session cookie: its name, its parameters and the domains it is cleared on.

Copied from ``libs.commons.auth.sessions.Cookies``. Each function returns the
keyword arguments for the web framework's ``set_cookie``; values the old code
read from the environment are passed in.
"""

from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import urlparse

from control_plane.auth.domain.session import SESSION_TTL_SECONDS

COOKIE_NAME = "harness_session"
# The old code picked this per environment, but every branch gave "none".
SAMESITE = "none"


def cookie_domains(allowed_origins: Iterable[str] | None) -> list[str]:
    """Domains the cookie is cleared on, from the allowed origins.

    ``localhost`` stays as is; any other host gives ``.<last two labels>``.
    Origins without an http(s) scheme are skipped.
    """
    domains = set()

    origins = [origin.strip() for origin in allowed_origins or () if origin.strip()]

    for origin in origins:
        if origin.startswith("http://") or origin.startswith("https://"):
            parsed = urlparse(origin)
            hostname = parsed.hostname

            if hostname:
                if hostname == "localhost":
                    domains.add("localhost")
                else:
                    parts = hostname.split(".")
                    if len(parts) >= 2:
                        root_domain = ".".join(parts[-2:])  # Get last 2 parts
                        domains.add(f".{root_domain}")
    return list(domains)


def set_cookie(session_id: str, max_age: int = SESSION_TTL_SECONDS) -> dict:
    """Set session cookie (default lifetime matches the session TTL)."""
    return {
        "key": COOKIE_NAME,
        "value": session_id,
        "max_age": max_age,
        "httponly": True,
        "secure": True,  # HTTPS only in production
        "samesite": SAMESITE,
        "path": "/",
    }


def clear_cookie() -> dict:
    return {
        "key": COOKIE_NAME,
        "value": "",
        "max_age": 0,
        "httponly": True,
        "secure": True,
        "samesite": SAMESITE,
        "path": "/",
    }


def clear_cookie_with_domain(domain: str) -> dict:
    """Clear cookie for a specific domain"""
    return {
        "key": COOKIE_NAME,
        "value": "",
        "max_age": 0,
        "httponly": True,
        "secure": True,
        "samesite": SAMESITE,
        "path": "/",
        "domain": domain,
    }
