"""
Abstract interface for static context used in system/assist prompts.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional


class StaticContextProvider(ABC):
    """Provides static context (HCP, sales, optional brand-specific) for prompts."""

    @abstractmethod
    def get_static_context(self, provider_user_id: str, data_path: Path) -> str:
        """Return HCP/territory static context for embedding in prompts."""
        ...

    @abstractmethod
    def get_sales_static_context(self, provider_user_id: str, data_path: Path) -> str:
        """Return territory-level sales snapshot for embedded context."""
        ...

    def get_brand_static_context(
        self, provider_user_id: str, data_path: Path
    ) -> Optional[str]:
        """Optional brand-specific static context (e.g. product). Default returns None."""
        return None
