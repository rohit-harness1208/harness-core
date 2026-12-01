"""What a client pack plugs into analytics (exported through sdk).

``FeatureExtractionFiles``: the client's post-call feature-extraction specs as
the admin feature-file editor manages them (which use cases exist, where each
spec lives in S3, the spec schema, and the extractor's spec cache). Core used
to import these from one client's old feature extractor and routing config
directly. A client without feature extraction registers nothing.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple


class FeatureExtractionFiles(ABC):
    @abstractmethod
    def routing_config(self) -> Dict[str, Any]:
        """The client's ``feature_extraction_routing`` block (``{}`` when it has
        none): ``sub_tas`` (each with its ``use_cases``) and ``use_cases`` (each
        with its ``product_name``)."""

    @abstractmethod
    def s3_location(self, use_case: str) -> Tuple[str, str]:
        """``(bucket, key)`` of a use case's spec; ``ValueError`` when the spec
        bucket is not configured."""

    @abstractmethod
    def spec_model(self) -> Any:
        """The pydantic model a spec file must validate against (it has
        ``features`` with ``feature_id``, ``anchors`` and ``use_case``)."""

    @abstractmethod
    def invalidate_cache(self, use_case: Optional[str] = None) -> None:
        """Drop the extractor's cached spec for ``use_case`` (all when None)."""


__all__ = ["FeatureExtractionFiles"]
