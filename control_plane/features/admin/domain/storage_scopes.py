"""The admin storage browser's named scopes.

Copied from ``libs/aws/s3_browser.py`` (``SCOPES`` and ``resolve_scope``). A
scope maps a name to a bucket and base prefix; the caller sends a scope name
and a relative path, never a bucket or an absolute key. Each scope is declared
by the feature that owns the location (``crm-audit``: call logging).
"""

from control_plane.connectors.storage.s3_browse import (
    StorageScope,
    StorageScopeNotFoundError,
)
from control_plane.features.call_logging import CRM_AUDIT_SCOPE

SCOPES: dict[str, StorageScope] = {
    CRM_AUDIT_SCOPE.name: CRM_AUDIT_SCOPE,
    # Feature-extraction spec JSONs are managed (read + write + backups) by
    # ``feature_extract_admin``, not through this read-only browser.
}


def resolve_scope(name: str) -> StorageScope:
    """The registry entry for *name*, or StorageScopeNotFoundError."""
    scope = SCOPES.get((name or "").strip())
    if scope is None:
        raise StorageScopeNotFoundError(f"Unknown storage scope: {name!r}")
    return scope
