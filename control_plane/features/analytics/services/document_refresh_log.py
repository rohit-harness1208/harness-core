"""The document/dataset refresh-log lookup (the chat's generic data-freshness
rows read it).

Copied from ``libs/workflow/tools/get_document_data_refresh_log.py``. Changes:
the refresh log is read through this feature's ``DatasetRefreshLogReader`` (the
same query) instead of ``libs.database``; it moved here from the orchestration
feature with the table's reader (analytics owns ``dataset_refresh_log``).
"""

import time

from libs.logging.logging import get_logger

from control_plane.database.engine import transaction
from control_plane.features.analytics.repositories.dataset_refresh_log import (
    DatasetRefreshLogReader,
)

logger = get_logger(__name__)


def get_latest_refresh_before(dataset_name: str, before_timestamp_ms: int):
    """The old repository call, one transaction each (as it opened one session)."""
    with transaction() as db:
        return DatasetRefreshLogReader(db).get_latest_refresh_before(
            dataset_name, before_timestamp_ms
        )


def get_document_data_refresh_log(doc_ids: list[str]):
    """Get the latest refresh timestamp for each document dataset before current run (read from PG).

    Args:
        doc_ids: List of document IDs to get refresh logs for

    Returns:
        dict: Mapping of doc_id to latest refresh data (refreshTimestamp, lastCheckTimestamp) or None
    """
    if not doc_ids:
        return {}

    refresh_log = {}
    current_timestamp = int(time.time() * 1000)

    for doc_id in doc_ids:
        try:
            row = get_latest_refresh_before(doc_id, current_timestamp)
            if row:
                refresh_log[doc_id] = {
                    "refreshTimestamp": row.get("refreshTimestamp"),
                    "lastCheckTimestamp": row.get("lastCheckTimestamp"),
                }
                logger.debug(f"Found refresh log for {doc_id}: {refresh_log[doc_id]}")
            else:
                logger.warning(f"No refresh log found for dataset: {doc_id}")
                refresh_log[doc_id] = None
        except Exception as e:
            logger.error(f"Error getting refresh log for {doc_id}: {e}")
            refresh_log[doc_id] = None

    return refresh_log
