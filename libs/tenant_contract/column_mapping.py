"""
Abstract interface for column mapping used in structured ingestion. Used by processors.
"""

from abc import ABC, abstractmethod
from typing import Dict


class ColumnMappingProvider(ABC):
    """Required columns and DATA_SOURCE_MAPPING for structured ingestion."""

    @abstractmethod
    def get_required_columns(self, tenant_id: str) -> Dict[str, Dict[str, str]]:
        """
        Return dict of required column mappings (e.g. hcp_cols, hcp_1_cols, site_cols).
        Keys are implementation-defined; values are source -> target column name dicts.
        """
        ...

    @abstractmethod
    def get_data_source_mapping(self, tenant_id: str) -> Dict[str, str]:
        """
        Return DATA_SOURCE_MAPPING: logical source name -> display name
        (e.g. dim_site -> "Site MDM Master", dim_hcp -> "HCP MDM Master").
        """
        ...
