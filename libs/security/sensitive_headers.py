"""The one list of request headers whose values must never be logged or sent
to Sentry, and a helper to redact them. Matching is case-insensitive."""

from typing import Any, Mapping

REDACTED = "[Filtered]"

SENSITIVE_HEADERS = frozenset(
    {
        "authorization",
        "cookie",
        "x-api-key",
        # Shared internal-route password (libs.commons.access_password).
        "x-access-password",
    }
)


def is_sensitive_header(name: str) -> bool:
    return name.lower() in SENSITIVE_HEADERS


def redact_headers(headers: Mapping[str, Any]) -> dict[str, Any]:
    """A plain-dict copy of ``headers`` with sensitive values replaced."""
    return {k: (REDACTED if is_sensitive_header(k) else v) for k, v in headers.items()}
