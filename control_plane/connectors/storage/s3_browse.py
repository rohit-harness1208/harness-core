"""Feature-agnostic S3 browsing primitives for the admin storage browser.

Three things live here and nothing else:

- a server-side **named scope registry** — a scope maps a name to a
  ``(bucket env var, base prefix)`` pair. The caller sends a scope name and a
  *relative* path; it never sends a bucket and never sends an absolute key.
- **path validation that rejects rather than normalizes** (``..``, leading
  ``/``, ``//``, control characters, percent-encoded variants of any of those,
  scheme-ish input, backslash / ``?`` / ``#``). ``posixpath.normpath`` would
  silently rewrite a hostile input into a valid in-scope key and hand back a
  working URL, i.e. turn an attack into a success; rejecting turns it into a
  400. The scope registry plus this validation is the *entire* traversal
  defence — there is deliberately no artifact-name or extension whitelist, so
  the composed key is re-asserted against the scope's base prefix after
  composition.
- **one-level listing and single-object presigning** — ``list_objects_v2`` with
  ``Delimiter="/"``, so folder-vs-file is classified from the S3 response
  itself (``CommonPrefixes`` vs ``Contents``) and never from a filename shape.

No CRM knowledge, no per-feature knowledge. boto3 is synchronous here (as it
is everywhere else in this repo); callers hop it onto a thread.

Copied from ``libs/aws/s3_browser.py``. Changes: the scope registry itself
(which scopes exist) moved to the admin feature
(``features/admin/domain/storage_scopes.py``), which lists the scopes features
declare; a scope names its bucket's Settings field (``bucket``) besides the
env var (``bucket_env``, still used in the error text), and the bucket is read
from Settings (raw, as the old ``os.getenv``) when resolved. S3 calls go
through ``S3Storage``'s boto3 pass-throughs on a client made like the old
``get_s3_client()``: region ``AWS_REGION`` read raw, ``us-west-2`` when unset
or blank (``browse_storage``).
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import unquote

from botocore.exceptions import ClientError
from libs.logging.logging import get_logger

from control_plane.config import Settings, get_settings
from control_plane.connectors.storage.s3 import S3Storage

logger = get_logger(__name__)

# The repo is inconsistent about the region default (s3_utils has none, the CRM
# writers pass none at all, webhook_s3 defaults to us-west-2 — the infra
# default). Pass it explicitly, with the infra default as the fallback.
DEFAULT_AWS_REGION = "us-west-2"

# Default presign lifetime. The library default (120s) is too short for a human
# reading JSON in a panel; the one existing presign route's 3600s is a
# long-lived credential for an audit artifact. 900s is long enough to read and
# download, short enough that a leaked URL expires within the session.
DEFAULT_PRESIGN_EXPIRY_SECONDS = 900

# The CDK fallback for an unset bucket variable is this literal string, so a
# misconfigured deploy resolves to a real-looking-but-wrong bucket name.
_UNCONFIGURED_BUCKET_SENTINELS = frozenset({"", "not-provided", "none", "null"})

_CONTROL_CHARS = frozenset([chr(c) for c in range(0x20)] + [chr(0x7F)])
# "://" needs no entry of its own: "//" already rejects every scheme-ish input.
_FORBIDDEN_SUBSTRINGS = ("..", "//", "\\", "?", "#")


class StorageScopeNotFoundError(LookupError):
    """No such scope in the registry. Routes answer 404 (never 400 — a 400
    would tell a caller which scope names exist)."""


class StorageNotConfiguredError(RuntimeError):
    """The scope's bucket env var is unset/placeholder. Routes answer an
    explicit error: a silent empty listing is indistinguishable from a
    misconfigured deploy."""


class InvalidStoragePathError(ValueError):
    """The relative path failed validation. Routes answer 400."""


class StorageObjectNotFoundError(LookupError):
    """The composed key does not resolve to an object. Routes answer 404."""


@dataclass(frozen=True)
class StorageScope:
    """A browsable location. ``bucket_env`` is an env var name, never a literal
    bucket: tenant isolation *is* bucket selection (one integrations bucket per
    env+tenant+product), so the env var is the tenant boundary."""

    name: str
    bucket_env: str
    base_prefix: str  # always ends with "/"
    # The Settings field holding ``bucket_env`` (read raw).
    bucket: Callable[[Settings], Optional[str]] = lambda settings: None
    writable: bool = False  # reserved for a future presigned-PUT endpoint


def browse_storage() -> S3Storage:
    """S3 with the old ``get_s3_client()`` region: ``AWS_REGION`` as set, else
    ``us-west-2`` (S3Storage falls back to ``aws.region``, which is
    ``us-west-2`` when the variable is unset or blank)."""
    return S3Storage(region=get_settings().storage.raw_aws_region)


def resolve_bucket(scope: StorageScope) -> str:
    """The scope's bucket, from its env var.

    ``AWS_S3_INTEGRATIONS_BUCKET`` has no code-level default in either writer,
    the Helm default is empty and the CDK fallback is the literal
    ``not-provided`` — so an unset variable must be an explicit error rather
    than an empty listing.
    """
    bucket = (scope.bucket(get_settings()) or "").strip()
    if bucket.lower() in _UNCONFIGURED_BUCKET_SENTINELS:
        raise StorageNotConfiguredError(
            f"Storage scope '{scope.name}' is not configured: "
            f"{scope.bucket_env} is not set for this deployment."
        )
    return bucket


def validate_relative_path(path: Optional[str], *, allow_empty: bool = True) -> str:
    """Return *path* unchanged if it is a safe scope-relative path, else raise.

    Rejects — never normalizes — ``..`` anywhere, a leading ``/``, ``//``,
    control characters, backslash / ``?`` / ``#``, scheme-ish input, and
    percent-encoded variants of any of those (``%2e%2e%2f``, ``..%2F``,
    ``%2f``, ``%00``). Deliberately *not* rejected: an unknown extension, an
    unfamiliar filename, a deep path, spaces, unicode — validation constrains
    path structure only, never naming, because the browser is generic and a
    legitimate object with an unexpected name must stay listable.
    """
    raw = path or ""
    if not raw:
        if allow_empty:
            return ""
        raise InvalidStoragePathError("path is required.")

    _reject_unsafe_structure(raw)

    # Percent-escapes that decode into path structure are escape attempts: the
    # decoded form must not introduce separators or any rejected substring.
    decoded = raw
    for _ in range(3):
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt
        _reject_unsafe_structure(decoded)
        if decoded.count("/") != raw.count("/"):
            raise InvalidStoragePathError(
                "Invalid path: percent-encoded path separators are not allowed."
            )
    return raw


def _reject_unsafe_structure(value: str) -> None:
    if value.startswith("/"):
        raise InvalidStoragePathError(
            "Invalid path: must be relative (no leading '/')."
        )
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad in value:
            raise InvalidStoragePathError(f"Invalid path: {bad!r} is not allowed.")
    if any(ch in _CONTROL_CHARS for ch in value):
        raise InvalidStoragePathError(
            "Invalid path: control characters are not allowed."
        )


def compose_key(scope: StorageScope, path: str) -> str:
    """``scope.base_prefix + path``, re-asserting the prefix afterwards.

    The re-check is deliberately *after* composition: it is the last line of
    the traversal defence, and there is no artifact-name whitelist behind it.
    """
    key = f"{scope.base_prefix}{path}"
    if not key.startswith(scope.base_prefix):
        raise InvalidStoragePathError("Invalid path: resolves outside the scope.")
    return key


def relative_path(scope: StorageScope, key: Optional[str]) -> Optional[str]:
    """*key* expressed relative to the scope's base prefix, or None when the
    key does not live under this scope at all."""
    if not key or not key.startswith(scope.base_prefix):
        return None
    return key[len(scope.base_prefix) :]


def _iso_z(value: Any) -> Optional[str]:
    if not isinstance(value, datetime):
        return None
    dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def list_level(
    storage: S3Storage,
    bucket: str,
    prefix: str,
    *,
    max_keys: int = 200,
    cursor: Optional[str] = None,
) -> dict:
    """List exactly one level under *prefix*.

    ``CommonPrefixes`` are folders, ``Contents`` are files — classification
    comes from the S3 response, never from a key's own shape, because a
    "folder" in S3 may exist only because a key below it exists. Folder
    markers are handled per the awkward cases: the key equal to the requested
    prefix (the console-created-folder convention echoes it back in
    ``Contents``) is dropped entirely, and any other key ending in ``/`` is
    emitted as a folder if ``CommonPrefixes`` did not already carry it — never
    as a 0-byte file.

    Returns ``{"entries": [...], "has_more": bool, "next_cursor": str | None}``
    with folders first; each entry carries the absolute ``key`` (the caller
    maps it back to a scope-relative path).
    """
    params: dict[str, Any] = {
        "Bucket": bucket,
        "Prefix": prefix,
        "Delimiter": "/",
        "MaxKeys": max_keys,
    }
    if cursor:
        params["ContinuationToken"] = cursor

    response = storage.list_objects_v2(**params)

    folders: list[dict] = []
    folder_keys: set[str] = set()
    for common_prefix in response.get("CommonPrefixes") or []:
        key = common_prefix.get("Prefix")
        if not key or key == prefix:
            continue
        folder_keys.add(key)
        folders.append({"type": "folder", "name": _segment_name(key), "key": key})

    files: list[dict] = []
    for obj in response.get("Contents") or []:
        key = obj.get("Key")
        if not key or key == prefix:
            # The requested prefix echoed back as a zero-byte folder marker.
            continue
        if key.endswith("/"):
            if key not in folder_keys:
                folder_keys.add(key)
                folders.append(
                    {"type": "folder", "name": _segment_name(key), "key": key}
                )
            continue
        files.append(
            {
                "type": "file",
                "name": _segment_name(key),
                "key": key,
                "size": obj.get("Size"),
                "last_modified": _iso_z(obj.get("LastModified")),
            }
        )

    return {
        "entries": folders + files,
        "has_more": bool(response.get("IsTruncated")),
        "next_cursor": response.get("NextContinuationToken"),
    }


def _segment_name(key: str) -> str:
    """Last path segment of a key or prefix (trailing '/' ignored)."""
    return key.rstrip("/").rsplit("/", 1)[-1]


def head_object(storage: S3Storage, bucket: str, key: str) -> dict:
    """``{content_type, size, last_modified}`` for one object.

    The content type comes from the object's own S3 metadata, never from an
    assumed extension. Raises StorageObjectNotFoundError so a nonexistent
    object 404s *before* a URL is minted.
    """
    try:
        response = storage.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        code = str((exc.response or {}).get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound", "403", "AccessDenied"}:
            raise StorageObjectNotFoundError(key) from exc
        raise
    return {
        "content_type": response.get("ContentType"),
        "size": response.get("ContentLength"),
        "last_modified": _iso_z(response.get("LastModified")),
    }


def presign_object(
    storage: S3Storage,
    bucket: str,
    key: str,
    *,
    expires_in: int = DEFAULT_PRESIGN_EXPIRY_SECONDS,
) -> dict:
    """One presigned GET for one object: ``{url, expires_in, expires_at}``.

    The bucket is always passed explicitly — ``s3_utils.generate_presigned_url``
    falls back to the data-ingestion bucket, so an implicit call would silently
    target the wrong one.
    """
    url = storage.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": key},
        ExpiresIn=expires_in,
    )
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)
    return {
        "url": url,
        "expires_in": expires_in,
        "expires_at": expires_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
