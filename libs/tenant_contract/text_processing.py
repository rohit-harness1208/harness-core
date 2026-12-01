"""
Abstract interface for tenant-specific text processing rules.
Implementations live in libs.tenant_configs.<tenant_id>.text_processing.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple


class TextProcessingProvider(ABC):
    """Provides tenant-specific text replacement rules applied after STT/LLM output."""

    @abstractmethod
    def get_text_replacements(self, tenant_id: str) -> List[Tuple[str, str, int]]:
        """
        Return a list of (pattern, replacement, re_flags) tuples.

        Each tuple is passed directly to re.sub(pattern, replacement, text, flags=re_flags).
        Return an empty list if the tenant requires no replacements.
        """

    def get_dictation_replacements(self, tenant_id: str) -> List[Tuple[str, str, int]]:
        """Conservative spelling aliases for dictation; no correction by default."""
        return []
