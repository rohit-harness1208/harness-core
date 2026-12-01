#!/usr/bin/env python3
"""
Runs Analytics Extractor

Extracts and processes run data for analytics using efficient GSI queries.
Creates normalized run-message records for detailed analytics.

Copied from ``processors/analytics_processors/runs_analytics_extractor.py``. Changes: reads go through ``Conversations`` (same queries, one transaction each); the table name is Settings ``analytics.runs_table_name`` (raw, the old default when unset).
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


class RunsAnalyticsExtractor(BaseAnalyticsExtractor):
    """Extracts run analytics data from PostgreSQL via run_repository."""

    def __init__(self):
        super().__init__(
            table_name=_or_default(get_settings().analytics.runs_table_name, "runs"),
            entity_type="RUN",
            gsi_name="TimeBasedCreatedAtIndex",
        )

    def get_items_in_time_range(
        self, start_timestamp: int, end_timestamp: int
    ) -> List[Dict[str, Any]]:
        return Conversations().list_runs_created_in_range(
            start_timestamp, end_timestamp, user_ids=None
        )

    def get_all_items(self) -> List[Dict[str, Any]]:
        return Conversations().list_all_runs()

    def process_items(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process run items into normalized run-message analytics format.

        Args:
            items: Raw run items from repository

        Returns:
            Processed run-message data ready for CSV export
        """
        run_messages_data = []
        total_runs = 0
        total_messages = 0

        for item in items:
            if item is None:
                continue
            total_runs += 1

            # PG data column is nullable; .get("data", {}) still returns None when key exists
            run_data_obj = item.get("data") or {}
            messages = run_data_obj.get("messages") or []

            # Check if run has tool calls
            has_tool_calls = self._check_has_tool_calls(messages)

            # Common run data
            run_base_data = {
                "run_id": item.get("runId", ""),
                "session_id": item.get("sessionId", ""),
                "user_id": item.get("userId", ""),
                "run_type": run_data_obj.get("run_type", ""),
                "call_id": run_data_obj.get("call_id", ""),
                "external_voice_tool_call_id": item.get("externalVoiceToolCallId", ""),
                "run_created_at": item.get("createdAt", ""),
                "run_updated_at": item.get("updatedAt", ""),
                "run_status": run_data_obj.get("status", ""),
                "run_summary": run_data_obj.get("summary_upto_this_run", ""),
                "has_tool_calls": has_tool_calls,
                "session_duration": item.get("sessionDuration", ""),
            }

            # Create one record per message
            if messages and isinstance(messages, list):
                for message_order, message in enumerate(messages, 1):
                    if not isinstance(message, dict):
                        continue

                    message_data = message.get("data") or {}
                    additional_kwargs = message_data.get("additional_kwargs") or {}

                    # Create run-message record
                    msg_created_at = additional_kwargs.get(
                        "created_at", message_data.get("created_at", "")
                    )
                    msg_updated_at = additional_kwargs.get(
                        "updated_at", message_data.get("updated_at", "")
                    )

                    run_message_record = {
                        **run_base_data,
                        "message_id": additional_kwargs.get("message_id", ""),
                        "message_type": message.get("type", "unknown"),
                        "message_created_at": msg_created_at,
                        "message_updated_at": msg_updated_at,
                        "message_order": message_order,
                        "run_duration_seconds": self.calculate_duration_seconds(
                            item.get("createdAt", ""), item.get("updatedAt", "")
                        ),
                        "message_duration_seconds": self.calculate_duration_seconds(
                            msg_created_at, msg_updated_at
                        ),
                    }

                    run_messages_data.append(run_message_record)
                    total_messages += 1
            else:
                # If no messages, create one record with empty message data
                run_message_record = {
                    **run_base_data,
                    "message_id": "",
                    "message_type": "",
                    "message_created_at": "",
                    "message_updated_at": "",
                    "message_order": 0,
                    "run_duration_seconds": self.calculate_duration_seconds(
                        item.get("createdAt", ""), item.get("updatedAt", "")
                    ),
                    "message_duration_seconds": "",
                }
                run_messages_data.append(run_message_record)

        logger.info(f"Processed {total_messages} messages from {total_runs} runs")
        return run_messages_data

    def _check_has_tool_calls(self, messages: List[Dict[str, Any]]) -> bool:
        """Check if run has any tool calls."""
        if not messages or not isinstance(messages, list):
            return False

        try:
            return any(
                (isinstance(msg, dict) and msg.get("type") == "tool")
                or (
                    isinstance(msg, dict)
                    and msg.get("data", {}).get("tool_calls")
                    and len(msg.get("data", {}).get("tool_calls", [])) > 0
                )
                for msg in messages
                if isinstance(msg, dict)
            )
        except Exception:
            return False

    def get_fieldnames(self) -> List[str]:
        """Get CSV fieldnames for run messages data."""
        return [
            "run_id",
            "session_id",
            "user_id",
            "run_type",
            "call_id",
            "external_voice_tool_call_id",
            "run_created_at",
            "run_updated_at",
            "run_status",
            "run_summary",
            "has_tool_calls",
            "session_duration",
            "message_id",
            "message_type",
            "message_created_at",
            "message_updated_at",
            "message_order",
            "run_duration_seconds",
            "message_duration_seconds",
        ]
