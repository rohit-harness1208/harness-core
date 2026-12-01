"""
Abstract interface for data sync (SFTP, preprocess, file layout). Used by processors.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict


class DataSyncAdapter(ABC):
    """SFTP config, preprocess pipeline, file layout. Implementations define per-identifier behavior."""

    @abstractmethod
    def get_sftp_config(self, tenant_id: str) -> Dict[str, Any]:
        """Return SFTP connection and path config for sync."""
        ...

    @abstractmethod
    def run_preprocess(
        self, tenant_id: str, source_path: str, dest_path: str, **kwargs: Any
    ) -> None:
        """Run tenant-specific preprocessing / column mapping from source to dest."""
        ...

    @abstractmethod
    def get_file_layout(self, tenant_id: str) -> Dict[str, Any]:
        """Return file layout (paths, naming) for sync."""
        ...
