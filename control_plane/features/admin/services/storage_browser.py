"""Scope resolution and entry shaping for the admin storage browser.

Holds no bucket names and no per-feature knowledge: it resolves the scope
through the registry in ``libs.aws.s3_browser``, validates the caller's
relative path, and maps absolute S3 keys back to scope-relative paths. boto3
is synchronous, so every S3 call is hopped onto a thread.

Copied from ``storage_browser/services/storage_service.py``. Changes: scopes
come from this feature's registry (``domain/storage_scopes.py``), the path and
listing helpers from the storage connector (``connectors/storage/s3_browse``),
each S3 call on a client made as the old ``get_s3_client()`` made one.
"""

import asyncio

from libs.data_models.storage.storage_models import (
    StorageEntry,
    StorageListing,
    StorageObject,
)
from libs.logging.logging import get_logger

from control_plane.connectors.storage import s3_browse as s3_browser
from control_plane.features.admin.domain.storage_scopes import resolve_scope

logger = get_logger(__name__)


def _parent_path(path: str) -> str | None:
    """The listing one level up, or None at the scope root."""
    trimmed = (path or "").rstrip("/")
    if not trimmed:
        return None
    head, _, _tail = trimmed.rpartition("/")
    return head


class StorageService:
    """Logic only — no FastAPI types, no SQL, no bucket literals."""

    @staticmethod
    async def list_path(
        scope_name: str,
        path: str = "",
        cursor: str | None = None,
        limit: int = 200,
    ) -> StorageListing:
        """One level under *path* within *scope_name*.

        A trailing "/" is appended when composing the listing prefix — the only
        adjustment made to caller input anywhere, and it cannot change which key
        is addressed. An empty ``entries`` list is a normal answer, not an error.
        """
        scope = resolve_scope(scope_name)
        bucket = s3_browser.resolve_bucket(scope)
        safe_path = s3_browser.validate_relative_path(path, allow_empty=True)

        prefix_path = safe_path
        if prefix_path and not prefix_path.endswith("/"):
            prefix_path = f"{prefix_path}/"
        prefix = s3_browser.compose_key(scope, prefix_path)

        result = await asyncio.to_thread(
            s3_browser.list_level,
            s3_browser.browse_storage(),
            bucket,
            prefix,
            max_keys=limit,
            cursor=cursor,
        )

        entries: list[StorageEntry] = []
        for raw in result.get("entries") or []:
            relative = s3_browser.relative_path(scope, raw.get("key"))
            if relative is None:
                # Cannot happen for keys under the composed prefix; skipped
                # rather than leaking an out-of-scope key to the client.
                continue
            entries.append(
                StorageEntry(
                    type=raw["type"],
                    name=raw["name"],
                    path=relative,
                    size=raw.get("size"),
                    last_modified=raw.get("last_modified"),
                )
            )

        return StorageListing(
            scope=scope.name,
            path=safe_path,
            parent_path=_parent_path(safe_path),
            entries=entries,
            has_more=bool(result.get("has_more")),
            next_cursor=result.get("next_cursor"),
        )

    @staticmethod
    async def get_object(scope_name: str, path: str) -> StorageObject:
        """Metadata plus exactly one presigned GET for one object.

        ``head_object`` runs first so a nonexistent object 404s *before* a URL
        is minted, and so the content type comes from the object's own S3
        metadata rather than an assumed extension.
        """
        scope = resolve_scope(scope_name)
        bucket = s3_browser.resolve_bucket(scope)
        safe_path = s3_browser.validate_relative_path(path, allow_empty=False)
        if safe_path.endswith("/"):
            # A folder prefix is not an object; same 404 as a missing key.
            raise s3_browser.StorageObjectNotFoundError(safe_path)

        key = s3_browser.compose_key(scope, safe_path)
        head = await asyncio.to_thread(
            s3_browser.head_object, s3_browser.browse_storage(), bucket, key
        )
        presigned = await asyncio.to_thread(
            s3_browser.presign_object, s3_browser.browse_storage(), bucket, key
        )

        return StorageObject(
            scope=scope.name,
            path=safe_path,
            name=safe_path.rsplit("/", 1)[-1],
            size=head.get("size"),
            content_type=head.get("content_type"),
            last_modified=head.get("last_modified"),
            url=presigned["url"],
            expires_in_seconds=presigned["expires_in"],
            expires_at=presigned["expires_at"],
        )
