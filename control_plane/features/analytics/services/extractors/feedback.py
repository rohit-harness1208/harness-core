#!/usr/bin/env python3
"""
Feedback Analytics Extractor

Extracts and processes feedback data for analytics using efficient GSI queries.

Copied from ``processors/analytics_processors/feedback_analytics_extractor.py``. Changes: reads go through ``Conversations`` (same queries, one transaction each); the table name is Settings ``analytics.feedback_table_name`` (raw, the old default when unset).
"""

from typing import Any, Dict, List

from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.features.analytics.services.extractors.base import (
    BaseAnalyticsExtractor,
    _or_default,
)
from control_plane.features.conversations import Conversations

logger = get_logger(__name__)


class FeedbackAnalyticsExtractor(BaseAnalyticsExtractor):
    """Extracts feedback analytics data from PostgreSQL via feedback_repository."""

    def __init__(self):
        super().__init__(
            table_name=_or_default(
                get_settings().analytics.feedback_table_name, "feedbacks"
            ),
            entity_type="FEEDBACK",
            gsi_name="TimeBasedIndex",
        )

    def get_items_in_time_range(
        self, start_timestamp: int, end_timestamp: int
    ) -> List[Dict[str, Any]]:
        return Conversations().list_feedbacks_created_in_range(
            start_timestamp, end_timestamp
        )

    def get_all_items(self) -> List[Dict[str, Any]]:
        return Conversations().list_all_feedbacks()

    def process_items(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process feedback items into analytics format.

        Args:
            items: Raw feedback items from repository

        Returns:
            Processed feedback data ready for CSV export
        """
        feedback_data = []

        for item in items:
            feedback_item = {
                "feedback_id": item.get("id", ""),
                "user_id": item.get("userId", ""),
                "session_id": item.get("sessionId", ""),
                "message_id": item.get("messageId", ""),
                "sentiment": item.get("sentiment", ""),
                "comment": item.get("comment", ""),
                "message": item.get("message", ""),
                "created_at": item.get("createdAt", ""),
                "duration_seconds": self.calculate_duration_seconds(
                    item.get("createdAt", ""), item.get("updatedAt", "")
                ),
            }

            feedback_data.append(feedback_item)

        logger.info(f"Processed {len(feedback_data)} feedback records")
        return feedback_data

    def get_fieldnames(self) -> List[str]:
        """Get CSV fieldnames for feedback data."""
        return [
            "feedback_id",
            "user_id",
            "session_id",
            "message_id",
            "sentiment",
            "comment",
            "message",
            "created_at",
            "duration_seconds",
        ]
