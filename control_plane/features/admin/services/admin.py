"""``Admin``: what the admin routes ask this feature to do (the storage browser)."""

from __future__ import annotations

from libs.data_models.storage.storage_models import StorageListing, StorageObject

from control_plane.features.admin.services.storage_browser import StorageService


class Admin:
    async def list_storage(
        self,
        scope_name: str,
        path: str = "",
        cursor: str | None = None,
        limit: int = 200,
    ) -> StorageListing:
        """One level of one storage scope (``StorageService.list_path``)."""
        return await StorageService.list_path(
            scope_name, path=path, cursor=cursor, limit=limit
        )

    async def get_storage_object(self, scope_name: str, path: str) -> StorageObject:
        """One object's metadata and presigned GET (``StorageService.get_object``)."""
        return await StorageService.get_object(scope_name, path)


__all__ = ["Admin"]
