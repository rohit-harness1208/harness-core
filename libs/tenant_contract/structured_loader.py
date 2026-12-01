"""
Abstract contract for HCP structured loader tenant configuration.
Provides all tenant-specific constants consumed by hcp_structured_loader.py.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class StructuredLoaderConfig:
    """All tenant-specific constants needed by hcp_structured_loader.py."""

    brand_normalization_rules: dict[str, str | None] = field(default_factory=dict)
    default_therapy_area: str = ""
    own_brand_names: frozenset[str] = field(default_factory=frozenset)
    hcp_metric_columns: list[tuple[str, str]] = field(default_factory=list)
    site_metric_columns: list[tuple[str, str]] = field(default_factory=list)
    site_static_text_columns: list[str] = field(default_factory=list)
    site_static_numeric_columns: list[str] = field(default_factory=list)
    publication_topic_flag_columns: list[tuple[str, str]] = field(default_factory=list)
    metric_prefix_to_product_key: dict[str, str] = field(default_factory=dict)


class StructuredLoaderConfigProvider(ABC):
    """Provides StructuredLoaderConfig for a tenant.

    Convention: libs.tenant_configs.<tenant_id>.structured_loader
    must expose get_structured_loader_config_provider().
    """

    @abstractmethod
    def get_config(self) -> StructuredLoaderConfig: ...
