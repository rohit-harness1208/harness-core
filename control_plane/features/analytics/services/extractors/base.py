#!/usr/bin/env python3
"""
Base Analytics Extractor

Provides common functionality for analytics extractors: time range handling,
data fetching via repository CRUD, and data processing utilities.

Copied from ``processors/analytics_processors/base_analytics_extractor.py``.
Adds ``_or_default`` (the old ``os.getenv(name, default)``: the default only
when the variable is unset).
"""

import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

import dateutil.parser
from libs.logging.logging import get_logger

logger = get_logger(__name__)


def _or_default(value, default):
    """``os.getenv(name, default)`` over a raw Settings value: ``default`` only
    when the variable is unset (``None``), a blank value is kept."""
    return default if value is None else value


class BaseAnalyticsExtractor:
    """Base class for analytics data extractors. Data is fetched via repository CRUD."""

    def __init__(
        self,
        table_name: str,
        entity_type: str,
        gsi_name: str = "TimeBasedCreatedAtIndex",
    ):
        """
        Initialize the extractor.

        Args:
            table_name: Legacy table name (kept for logging/compat)
            entity_type: Entity type (SESSION, RUN, FEEDBACK, notification)
            gsi_name: Legacy GSI name (kept for logging/compat)
        """
        self.table_name = table_name
        self.entity_type = entity_type
        self.gsi_name = gsi_name
        self.time_attribute = "createdAt"

    def get_time_range(self, hours: int = 1) -> Tuple[datetime, datetime, int, int]:
        """
        Get timestamp range for filtering with 15-minute buffer.

        Args:
            hours: Number of hours to look back

        Returns:
            Tuple of (start_time, end_time, start_timestamp_ms, end_timestamp_ms)
        """
        now = datetime.now(timezone.utc)
        end_time = now - timedelta(minutes=15)
        start_time = end_time - timedelta(hours=hours)
        start_timestamp = int(start_time.timestamp() * 1000)
        end_timestamp = int(end_time.timestamp() * 1000)

        logger.info(
            f"Time range filter (with 15min buffer): {start_time} to {end_time}"
        )
        return start_time, end_time, start_timestamp, end_timestamp

    def get_items_in_time_range(
        self,
        start_timestamp: int,
        end_timestamp: int,
    ) -> List[Dict[str, Any]]:
        """
        Fetch items with time attribute in [start_timestamp, end_timestamp].
        Subclasses implement via repository (e.g. list_*_created_in_range).
        Timestamps are in milliseconds unless the subclass overrides get_time_range to use seconds (e.g. notifications).

        Returns:
            List of raw items (dicts) for process_items.
        """
        raise NotImplementedError(
            "Subclasses must implement get_items_in_time_range using repository"
        )

    def get_all_items(self) -> List[Dict[str, Any]]:
        """
        Fetch all items for this entity. Subclasses implement via repository.

        Returns:
            List of raw items (dicts) for process_items.
        """
        raise NotImplementedError(
            "Subclasses must implement get_all_items using repository"
        )

    def clean_string(self, value: Any) -> str:
        """Clean string values to prevent CSV issues."""
        if value is None:
            return ""
        str_value = str(value)
        # Replace commas with spaces and newlines/carriage returns with spaces
        cleaned = re.sub(r"[,\r\n]+", " ", str_value)
        # Remove extra whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def convert_unix_timestamp(self, timestamp: Any) -> str:
        """Convert Unix timestamp or ISO string to UTC datetime format."""
        if not timestamp:
            return ""

        try:
            # Handle ISO format strings like "2025-10-29T23:59:35.321000+05:30"
            if isinstance(timestamp, str) and (
                "T" in timestamp or "+" in timestamp or "Z" in timestamp
            ):
                dt = dateutil.parser.parse(timestamp)
                # Convert to UTC and format
                dt_utc = dt.utctimetuple()
                return datetime(*dt_utc[:6]).strftime("%Y-%m-%d %H:%M:%S.%f")[
                    :-3
                ]  # Include milliseconds

            # Handle string that might be Unix timestamp
            if isinstance(timestamp, str):
                try:
                    timestamp = float(timestamp)
                except ValueError:
                    # If can't convert to float, return cleaned string
                    return self.clean_string(timestamp)

            # Handle numeric Unix timestamps (could be seconds or milliseconds)
            # Include Decimal type from DynamoDB
            if isinstance(timestamp, (int, float, Decimal)):
                # Convert Decimal to float
                timestamp_float = float(timestamp)

                # If timestamp is very large, it might be in milliseconds
                if timestamp_float > 1e10:  # Milliseconds
                    timestamp_float = timestamp_float / 1000

                dt = datetime.fromtimestamp(timestamp_float)
                return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]  # Include milliseconds

            # If we get here, we don't know what format it is
            return self.clean_string(timestamp)

        except (ValueError, TypeError, OSError):
            # If conversion fails, return the original value cleaned
            return self.clean_string(timestamp)

    def calculate_duration_seconds(self, created_at: Any, updated_at: Any) -> str:
        """Calculate duration between created_at and updated_at in seconds."""
        if not created_at or not updated_at:
            return ""

        try:
            # Convert both timestamps to float (assuming they are in milliseconds)
            created_timestamp = (
                float(created_at)
                if isinstance(created_at, (str, Decimal))
                else created_at
            )
            updated_timestamp = (
                float(updated_at)
                if isinstance(updated_at, (str, Decimal))
                else updated_at
            )

            # Convert from milliseconds to seconds if needed
            if created_timestamp > 1e10:
                created_timestamp = created_timestamp / 1000
            if updated_timestamp > 1e10:
                updated_timestamp = updated_timestamp / 1000

            duration = updated_timestamp - created_timestamp
            return str(round(duration, 2))  # Round to 2 decimal places

        except (ValueError, TypeError):
            return ""

    def extract_data(self, last_hours: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Extract data with optional time filtering. Uses repository CRUD via
        get_items_in_time_range / get_all_items.

        Args:
            last_hours: Number of hours to look back, None for all data

        Returns:
            List of extracted and processed data records
        """
        if last_hours:
            logger.info(f"Extracting {self.entity_type} data (last {last_hours} hours)")
            start_time, end_time, start_timestamp, end_timestamp = self.get_time_range(
                last_hours
            )
            items = self.get_items_in_time_range(start_timestamp, end_timestamp)
        else:
            logger.info(f"Extracting all {self.entity_type} data")
            items = self.get_all_items()

        return self.process_items(items)

    def process_items(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process extracted items into final format.
        Must be implemented by subclasses.

        Args:
            items: Raw items from repository (list of dicts)

        Returns:
            Processed items ready for CSV export
        """
        raise NotImplementedError("Subclasses must implement process_items method")
