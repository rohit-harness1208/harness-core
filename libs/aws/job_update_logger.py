"""
Job-update CSV logger.

Persists a single job-update record as an upserted row in a per-job, per-day CSV
object in the data-ingestion S3 bucket.  This is a durable, queryable record of
every job run that lives alongside (and independently of) the transient Slack
notifications.

Single responsibility: take a :class:`JobUpdateRecord` and upsert it into S3.
It has no knowledge of any job's business logic — callers build the record.
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd
from botocore.exceptions import ClientError

from libs.logging.logging import get_logger

from .s3_utils import get_s3_client

logger = get_logger(__name__)

# CSV column order (also the schema for a freshly created object).
CSV_COLUMNS = [
    "timestamp",
    "data_date",
    "environment",
    "tenant",
    "job_name",
    "event",
    "status",
    "duration",
    "s3_path",
    "error_message",
    "details",
]

# A row is unique per (job_name, event, data_date); a repeated write upserts it.
_UPSERT_KEYS = ["job_name", "event", "data_date"]


@dataclass
class JobUpdateRecord:
    """Data holder for one job-update row (fields mirror :data:`CSV_COLUMNS`).

    ``details`` is an arbitrary metrics dict serialized to a JSON string on write.
    ``timestamp`` is the write time and is filled in by the logger.
    """

    data_date: str
    environment: str
    job_name: str
    event: str
    tenant: str = ""
    status: str = ""
    duration: str = ""
    s3_path: str = ""
    error_message: str = ""
    details: dict[str, Any] = field(default_factory=dict)


class JobUpdateLogger:
    """Upsert :class:`JobUpdateRecord` rows into a per-job/day CSV object in S3.

    Object key: ``job-updates/{environment}/{data_date}/{job_name}.csv`` — one
    object per job, per day, per environment.  Each object is single-writer, so
    the read-modify-write upsert is race-free across pods.

    All S3 I/O is wrapped so a logging failure is swallowed (warning-logged) and
    never propagates into the job that is being logged.
    """

    def __init__(
        self,
        bucket_name: Optional[str] = None,
        region: Optional[str] = None,
    ):
        self._bucket = bucket_name or self._resolve_bucket()
        self._region = region

    @staticmethod
    def _resolve_bucket() -> Optional[str]:
        """Resolve the target bucket, or ``None`` when it cannot be determined."""
        bucket = os.getenv("AWS_S3_DATA_INGESTION_BUCKET")
        if bucket:
            return bucket
        environment = os.getenv("ENVIRONMENT")
        if environment:
            return f"aws-s3-{environment}-gene-harness-data-ingestion-bucket"
        return None

    @staticmethod
    def _object_key(record: JobUpdateRecord) -> str:
        return (
            f"job-updates/{record.environment}/{record.data_date}/{record.job_name}.csv"
        )

    def log_update(self, record: JobUpdateRecord) -> bool:
        """Upsert ``record`` into its CSV object in S3.

        :return: True on success, False on no-op or swallowed failure.
        """
        if not self._bucket:
            logger.warning(
                "JobUpdateLogger: no S3 bucket resolved "
                "(AWS_S3_DATA_INGESTION_BUCKET / ENVIRONMENT unset) — "
                "skipping job-update log for job=%s event=%s.",
                record.job_name,
                record.event,
            )
            return False

        key = self._object_key(record)
        try:
            s3_client = get_s3_client(self._region)
            df = self._read_csv(s3_client, key)
            df = self._upsert_row(df, record)
            self._write_csv(s3_client, key, df)
            return True
        except Exception as exc:  # noqa: BLE001 — logging must never break the job
            logger.warning(
                "JobUpdateLogger: failed to persist job-update log to "
                "s3://%s/%s (job=%s event=%s): %s",
                self._bucket,
                key,
                record.job_name,
                record.event,
                exc,
            )
            return False

    def _read_csv(self, s3_client, key: str) -> pd.DataFrame:
        """Read the CSV object into a DataFrame, or an empty schema frame if absent."""
        try:
            response = s3_client.get_object(Bucket=self._bucket, Key=key)
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code")
            if error_code in ("NoSuchKey", "404", "NoSuchBucket"):
                return pd.DataFrame(columns=CSV_COLUMNS)
            raise
        # Read every column as string so upsert-key comparisons are stable.
        df = pd.read_csv(io.BytesIO(response["Body"].read()), dtype=str)
        return df.reindex(columns=CSV_COLUMNS).fillna("")

    def _upsert_row(self, df: pd.DataFrame, record: JobUpdateRecord) -> pd.DataFrame:
        """Replace an existing (job_name, event, data_date) row, else append."""
        row = self._record_to_row(record)

        if not df.empty:
            mask = pd.Series(True, index=df.index)
            for key in _UPSERT_KEYS:
                mask &= df[key].astype(str) == str(row[key])
            df = df.loc[~mask]

        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        return df.reindex(columns=CSV_COLUMNS)

    @staticmethod
    def _record_to_row(record: JobUpdateRecord) -> dict[str, str]:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data_date": record.data_date,
            "environment": record.environment,
            "tenant": record.tenant,
            "job_name": record.job_name,
            "event": record.event,
            "status": record.status,
            "duration": record.duration,
            "s3_path": record.s3_path,
            "error_message": record.error_message,
            "details": json.dumps(record.details or {}, default=str),
        }

    def _write_csv(self, s3_client, key: str, df: pd.DataFrame) -> None:
        buffer = io.StringIO()
        df.to_csv(buffer, index=False)
        s3_client.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=buffer.getvalue().encode("utf-8"),
            ContentType="text/csv",
        )
