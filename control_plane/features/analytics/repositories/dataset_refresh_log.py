"""Read the dataset refresh log: when each dataset or document was last refreshed.

Copied from ``libs/database/dataset_refresh_log_repository.py``
(``get_latest_refresh_before`` and the dict it returns; the writes stay with the
table's owner). The table belongs to analytics (this feature; moved here from the
orchestration feature); it is read through an inline ``sqlalchemy.table()``
stand-in as before; the query is the same: latest row with
``last_check_timestamp`` before the given time.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import column as sa_column
from sqlalchemy import select
from sqlalchemy import table as sa_table
from sqlalchemy.orm import Session

# The model belongs to analytics (``DatasetRefreshLog``).
_DATASET_REFRESH_LOG = sa_table(
    "dataset_refresh_log",
    sa_column("dataset_name"),
    sa_column("refresh_timestamp"),
    sa_column("last_check_timestamp"),
    sa_column("run_id"),
    sa_column("processing_metrics"),
)


def _row_to_api_dict(row: Any) -> dict[str, Any]:
    """Map a refresh log row to the API-shaped dict (camelCase)."""
    return {
        "datasetName": row.dataset_name,
        "refreshTimestamp": row.refresh_timestamp,
        "lastCheckTimestamp": row.last_check_timestamp,
        "runId": row.run_id,
        "processingMetrics": row.processing_metrics,
    }


class DatasetRefreshLogReader:
    def __init__(self, session: Session) -> None:
        self._session = session

    def get_latest_refresh_before(
        self, dataset_name: str, before_timestamp_ms: int
    ) -> dict[str, Any] | None:
        """
        Get the latest refresh record for a dataset where last_check_timestamp < before_timestamp_ms
        (equivalent to DynamoDB GSI gsiLatestRefresh query). Returns API-shaped dict or None.
        """
        if not dataset_name:
            return None
        t = _DATASET_REFRESH_LOG
        row = self._session.execute(
            select(t)
            .where(
                t.c.dataset_name == dataset_name,
                t.c.last_check_timestamp.isnot(None),
                t.c.last_check_timestamp < before_timestamp_ms,
            )
            .order_by(t.c.last_check_timestamp.desc())
            .limit(1)
        ).first()
        if not row:
            return None
        return _row_to_api_dict(row)


__all__ = ["DatasetRefreshLogReader"]
