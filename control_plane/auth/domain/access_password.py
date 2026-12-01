"""Shared access password: the pure PBKDF2 parts.

Copied from ``libs.commons.access_password``. The tenant's ``tenant_settings``
row ``access_password`` holds only a salted PBKDF2 hash, never the plaintext:

    {"algorithm": "pbkdf2_sha256", "iterations": 600000,
     "salt": "<base64>", "hash": "<base64>"}

The cache, the settings lookup and the request check are in
``services/access_password.py``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import os
from typing import Any

from control_plane.auth.domain.errors import AccessPasswordNotConfigured

ACCESS_PASSWORD_HEADER = "X-Access-Password"
ALGORITHM = "pbkdf2_sha256"
DEFAULT_ITERATIONS = 600_000  # OWASP 2023 guidance for PBKDF2-HMAC-SHA256
MIN_ITERATIONS = 100_000
MAX_ITERATIONS = 5_000_000
SALT_BYTES = 16


def hash_password(
    password: str, *, iterations: int = DEFAULT_ITERATIONS, salt: bytes | None = None
) -> dict[str, Any]:
    """The ``tenant_settings`` value for ``password`` (fresh random salt)."""
    salt = salt if salt is not None else os.urandom(SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return {
        "algorithm": ALGORITHM,
        "iterations": iterations,
        "salt": base64.b64encode(salt).decode(),
        "hash": base64.b64encode(digest).decode(),
    }


def parse_record(record: Any) -> tuple[int, bytes, bytes] | None:
    """(iterations, salt, hash) of a well-formed record, else None."""
    if not isinstance(record, dict) or record.get("algorithm") != ALGORITHM:
        return None
    iterations = record.get("iterations")
    if (
        not isinstance(iterations, int)
        or isinstance(iterations, bool)
        or not MIN_ITERATIONS <= iterations <= MAX_ITERATIONS
    ):
        return None
    try:
        salt = base64.b64decode(record["salt"], validate=True)
        expected = base64.b64decode(record["hash"], validate=True)
    except (KeyError, TypeError, ValueError, binascii.Error):
        return None
    if len(salt) < 8 or len(expected) < 16:
        return None
    return iterations, salt, expected


def check_password(password: str, record: Any) -> bool:
    """Constant-time check of ``password`` against a stored record. Raises
    the not-configured error for a malformed record."""
    parsed = parse_record(record)
    if parsed is None:
        raise AccessPasswordNotConfigured()
    iterations, salt, expected = parsed
    actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return hmac.compare_digest(actual, expected)
