"""Background handlers: queue messages, scheduled jobs and event subscribers."""

from control_plane.events import EventBus
from control_plane.features.analytics.jobs.extract_features import (
    ExtractFeatures,
    FeatureExtractor,
)
from control_plane.features.call_logging import PostCallSubmitted


def subscribe_jobs(
    bus: EventBus, extractor: FeatureExtractor, default_tenant: str = ""
) -> None:
    """Subscribe this feature's event handlers."""
    bus.subscribe(PostCallSubmitted, ExtractFeatures(extractor, default_tenant))


__all__ = ["ExtractFeatures", "FeatureExtractor", "subscribe_jobs"]
