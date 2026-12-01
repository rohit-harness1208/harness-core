"""
Dataset refresh log repository: read/write dataset refresh log in PostgreSQL (sync).

Used for dual-write (DynamoDB + PG) and read-from-PG during DatasetRefreshLog migration.
Returns API-shaped dicts (camelCase keys) for compatibility with existing call sites.
"""

from __future__ import annotations

from typing import Any

from libs.database.sync_models import DatasetRefreshLog as DatasetRefreshLogModel
from libs.database.sync_session import SyncSessionLocal


def _row_to_api_dict(row: DatasetRefreshLogModel) -> dict[str, Any]:
    """Map DatasetRefreshLog model to API-shaped dict (camelCase)."""
    return {
        "datasetName": row.dataset_name,
        "refreshTimestamp": row.refresh_timestamp,
        "lastCheckTimestamp": row.last_check_timestamp,
        "runId": row.run_id,
        "processingMetrics": row.processing_metrics,
    }


def insert(
    dataset_name: str,
    refresh_timestamp: int,
    last_check_timestamp: int | None = None,
    run_id: str | None = None,
    processing_metrics: dict[str, Any] | None = None,
) -> bool:
    """
    Insert a dataset refresh log row. Returns True on success.
    """
    if not dataset_name or refresh_timestamp is None:
        return False
    db = SyncSessionLocal()
    try:
        row = DatasetRefreshLogModel(
            dataset_name=dataset_name[:512],
            refresh_timestamp=refresh_timestamp,
            last_check_timestamp=last_check_timestamp or refresh_timestamp,
            run_id=run_id[:255] if run_id else None,
            processing_metrics=processing_metrics,
        )
        db.add(row)
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_latest_refresh(dataset_name: str) -> dict[str, Any] | None:
    """
    Get the latest refresh record for a dataset (by refresh_timestamp desc).
    Returns API-shaped dict or None.
    """
    if not dataset_name:
        return None
    db = SyncSessionLocal()
    try:
        row = (
            db.query(DatasetRefreshLogModel)
            .filter(DatasetRefreshLogModel.dataset_name == dataset_name)
            .order_by(DatasetRefreshLogModel.refresh_timestamp.desc())
            .limit(1)
            .first()
        )
        if not row:
            return None
        return _row_to_api_dict(row)
    finally:
        db.close()


def get_latest_refresh_before(
    dataset_name: str, before_timestamp_ms: int
) -> dict[str, Any] | None:
    """
    Get the latest refresh record for a dataset where last_check_timestamp < before_timestamp_ms
    (equivalent to DynamoDB GSI gsiLatestRefresh query). Returns API-shaped dict or None.
    """
    if not dataset_name:
        return None
    db = SyncSessionLocal()
    try:
        row = (
            db.query(DatasetRefreshLogModel)
            .filter(
                DatasetRefreshLogModel.dataset_name == dataset_name,
                DatasetRefreshLogModel.last_check_timestamp.isnot(None),
                DatasetRefreshLogModel.last_check_timestamp < before_timestamp_ms,
            )
            .order_by(DatasetRefreshLogModel.last_check_timestamp.desc())
            .limit(1)
            .first()
        )
        if not row:
            return None
        return _row_to_api_dict(row)
    finally:
        db.close()


def batch_insert(
    items: list[dict[str, Any]],
) -> int:
    """
    Insert multiple refresh log rows. Each item must have dataset_name and refresh_timestamp;
    last_check_timestamp defaults to refresh_timestamp, optional run_id, processing_metrics.
    Returns count of inserted rows.
    """
    if not items:
        return 0
    db = SyncSessionLocal()
    count = 0
    try:
        for item in items:
            dataset_name = (
                item.get("datasetName") or item.get("dataset_name") or ""
            ).strip()[:512]
            refresh_ts = item.get("refreshTimestamp") or item.get("refresh_timestamp")
            if not dataset_name or refresh_ts is None:
                continue
            last_check = (
                item.get("lastCheckTimestamp")
                or item.get("last_check_timestamp")
                or refresh_ts
            )
            run_id = item.get("runId") or item.get("run_id")
            metrics = item.get("processingMetrics") or item.get("processing_metrics")
            row = DatasetRefreshLogModel(
                dataset_name=dataset_name,
                refresh_timestamp=int(refresh_ts),
                last_check_timestamp=int(last_check),
                run_id=str(run_id)[:255] if run_id else None,
                processing_metrics=metrics if isinstance(metrics, dict) else None,
            )
            db.add(row)
            count += 1
        db.commit()
        return count
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
