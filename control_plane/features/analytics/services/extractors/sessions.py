#!/usr/bin/env python3
"""
Sessions Analytics Extractor

Extracts and processes session data for analytics using efficient GSI queries.

Copied from ``processors/analytics_processors/sessions_analytics_extractor.py``. Changes: reads go through ``Conversations`` (same queries, one transaction each); the table name is Settings ``analytics.session_table_name`` (raw, the old default when unset).
"""

import json
from typing import Any, Dict, List

from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.features.analytics.services.extractors.base import (
    BaseAnalyticsExtractor,
    _or_default,
)
from control_plane.features.conversations import Conversations

logger = get_logger(__name__)


class SessionsAnalyticsExtractor(BaseAnalyticsExtractor):
    """Extracts session analytics data from PostgreSQL via session_repository."""

    def __init__(self):
        super().__init__(
            table_name=_or_default(
                get_settings().analytics.session_table_name, "sessions"
            ),
            entity_type="SESSION",
            gsi_name="TimeBasedCreatedAtIndex",
        )

    def get_items_in_time_range(
        self, start_timestamp: int, end_timestamp: int
    ) -> List[Dict[str, Any]]:
        return Conversations().list_sessions_created_in_range(
            start_timestamp, end_timestamp
        )

    def get_all_items(self) -> List[Dict[str, Any]]:
        return Conversations().list_all_sessions()

    def count_runs_for_session(self, session_id: str) -> int:
        """Count total runs for a given session (read from PG)."""
        if not session_id:
            return 0

        try:
            return Conversations().count_runs(session_id)
        except Exception as e:
            logger.warning(f"Error counting runs for session {session_id}: {e}")
            return 0

    def _get_device_type(self, device_metadata: Dict[str, Any]) -> str:
        """Determine device type based on is_mobile, is_tablet, is_pc flags."""
        if not device_metadata or not isinstance(device_metadata, dict):
            return "unknown"
        if device_metadata.get("is_mobile", False):
            return "mobile"
        elif device_metadata.get("is_tablet", False):
            return "tablet"
        elif device_metadata.get("is_pc", False):
            return "pc"
        else:
            return "unknown"

    def process_items(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process session items into analytics format.

        Args:
            items: Raw session items from repository

        Returns:
            Processed session data ready for CSV export
        """
        sessions_data = []

        for item in items:
            if item is None:
                continue
            # Count runs for this session
            total_runs = self.count_runs_for_session(item.get("sessionId", ""))

            # Extract and flatten device metadata (PG may store None)
            device_metadata = item.get("deviceMetadata") or {}

            # Extract and flatten log rating metadata (PG may store None)
            log_rating = item.get("logRating") or {}

            session_data = {
                "session_id": item.get("sessionId", ""),
                "user_id": item.get("userId", ""),
                "provider_user_id": item.get("providerUserId", ""),
                "session_type": item.get("sessionType", ""),
                "session_title": item.get("sessionTitle", ""),
                "created_at": item.get("createdAt", ""),
                "updated_at": item.get("updatedAt", ""),
                "deleted_at": item.get("deletedAt", ""),
                "conversation_summary": item.get("conversationSummary", ""),
                "actionable_items": (
                    json.dumps(item.get("actionable_items", []))
                    if item.get("actionable_items")
                    else ""
                ),
                "ae_flag": item.get("aeFlag", ""),
                "pc_flag": item.get("pcFlag", ""),
                "total_runs": total_runs,
                "duration_seconds": self.calculate_duration_seconds(
                    item.get("createdAt", ""), item.get("updatedAt", "")
                ),
                # Flattened device metadata fields (nested values may be None in PG)
                "browser_family": (device_metadata.get("browser") or {}).get(
                    "family", ""
                ),
                "browser_version": (device_metadata.get("browser") or {}).get(
                    "version", ""
                ),
                "os_family": (device_metadata.get("os") or {}).get("family", ""),
                "os_version": (device_metadata.get("os") or {}).get("version", ""),
                "device_family": (device_metadata.get("device") or {}).get(
                    "family", ""
                ),
                "device_brand": (device_metadata.get("device") or {}).get("brand", ""),
                "device_model": (device_metadata.get("device") or {}).get("model", ""),
                "is_mobile": device_metadata.get("is_mobile", False),
                "is_tablet": device_metadata.get("is_tablet", False),
                "is_pc": device_metadata.get("is_pc", False),
                "is_bot": device_metadata.get("is_bot", False),
                "device_type": self._get_device_type(device_metadata),
                # Flattened log rating fields (at end for backward compatibility)
                "log_rating_facts_quantifiable": log_rating.get(
                    "facts_quantifiable", False
                ),
                "log_rating_customer_cues": log_rating.get("customer_cues", False),
                "log_rating_strategy": log_rating.get("strategy", False),
                "log_rating_actionability": log_rating.get("actionability", False),
                "log_rating_score": log_rating.get("score", 0),
                "log_rating_insight_level": log_rating.get("insight_level", ""),
                "log_rating_feedback": log_rating.get("feedback", ""),
            }

            sessions_data.append(session_data)

        logger.info(f"Processed {len(sessions_data)} session records")
        return sessions_data

    def get_fieldnames(self) -> List[str]:
        """Get CSV fieldnames for sessions data."""
        return [
            "session_id",
            "user_id",
            "provider_user_id",
            "session_type",
            "session_title",
            "created_at",
            "updated_at",
            "deleted_at",
            "conversation_summary",
            "actionable_items",
            "ae_flag",
            "pc_flag",
            "total_runs",
            "duration_seconds",
            "browser_family",
            "browser_version",
            "os_family",
            "os_version",
            "device_family",
            "device_brand",
            "device_model",
            "is_mobile",
            "is_tablet",
            "is_pc",
            "is_bot",
            "device_type",
            # Log rating fields at end for backward compatibility with existing CSVs
            "log_rating_facts_quantifiable",
            "log_rating_customer_cues",
            "log_rating_strategy",
            "log_rating_actionability",
            "log_rating_score",
            "log_rating_insight_level",
            "log_rating_feedback",
        ]
