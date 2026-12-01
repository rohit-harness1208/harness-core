import logging
import os
import re
from datetime import date, datetime, timezone
from io import BytesIO, StringIO

import boto3
import pandas as pd

logger = logging.getLogger(__name__)

SESSION_ID_PATTERN = re.compile(r"Acme:child_call_\d+:(.+)")

# call_gt_external_id started flowing from this date
GT_EXTERNAL_ID_START_DATE = date(2026, 3, 18)


def _read_crm_commercial_interactions_raw() -> pd.DataFrame:
    """Read the latest merged CRM interactions parquet from S3."""
    bucket = os.getenv("AWS_S3_DATA_INGESTION_BUCKET")
    if not bucket:
        logger.warning("AWS_S3_DATA_INGESTION_BUCKET not set, skipping CRM S3 read")
        return pd.DataFrame()

    s3_key = "data/raw/crm_interactions.parquet"

    try:
        s3_client = boto3.client("s3")
        response = s3_client.get_object(Bucket=bucket, Key=s3_key)
        return pd.read_parquet(BytesIO(response["Body"].read()))

    except Exception as e:
        error_code = getattr(e, "response", {}).get("Error", {}).get("Code")
        if error_code in {"NoSuchKey", "404"}:
            logger.warning(f"No file found at s3://{bucket}/{s3_key}")
            return pd.DataFrame()
        logger.error(f"Error reading CRM interactions from S3: {e}", exc_info=True)
        return pd.DataFrame()


def _extract_session_id(call_gt_external_id) -> str | None:
    """Extract HARNESS session_id from call_gt_external_id when present."""
    if pd.isna(call_gt_external_id):
        return None

    match = SESSION_ID_PATTERN.search(str(call_gt_external_id))
    return match.group(1) if match else None


def _normalize_mdm_id(value) -> str | None:
    """Normalize MDM IDs from CRM data for reliable string comparison."""
    if pd.isna(value):
        return None

    normalized = str(value).strip()
    if not normalized or normalized.lower() in {"none", "null", "nan"}:
        return None

    if normalized.endswith(".0") and normalized[:-2].isdigit():
        return normalized[:-2]

    return normalized


def read_crm_commercial_interactions(
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """Read and merge raw CRM commercial interactions parquet parts from S3.

    Reads today's date folder (contains cumulative data), then filters
    crm_call_datetime to the selected date range. Extracts session_id from
    call_gt_external_id where present.

    Returns DataFrame with columns: crm_user_id, extracted_session_id.
    Returns empty DataFrame on any failure.
    """
    try:
        df = _read_crm_commercial_interactions_raw()
        if df.empty:
            return pd.DataFrame()

        if "call_gt_external_id" not in df.columns:
            logger.warning("call_gt_external_id column not found in CRM data")
            return pd.DataFrame()

        df = df[df["call_gt_external_id"].notna()]

        if "crm_call_datetime" in df.columns:
            range_start = max(
                start_dt,
                datetime(
                    GT_EXTERNAL_ID_START_DATE.year,
                    GT_EXTERNAL_ID_START_DATE.month,
                    GT_EXTERNAL_ID_START_DATE.day,
                    tzinfo=timezone.utc,
                ),
            )
            df["crm_call_datetime"] = pd.to_datetime(
                df["crm_call_datetime"], errors="coerce", utc=True
            )
            df = df[
                (df["crm_call_datetime"] >= range_start)
                & (df["crm_call_datetime"] < end_dt)
            ]

        df["extracted_session_id"] = df["call_gt_external_id"].apply(
            _extract_session_id
        )
        df = df[df["extracted_session_id"].notna()]

        return df[["crm_user_id", "extracted_session_id"]]

    except Exception as e:
        logger.error(f"Error reading CRM interactions from S3: {e}", exc_info=True)
        return pd.DataFrame()


def _parse_recorded_call_date(value):
    """Return the calendar date encoded in call_date without UTC shifting."""
    if pd.isna(value):
        return pd.NaT

    try:
        return pd.Timestamp(pd.Timestamp(value).date())
    except (TypeError, ValueError):
        return pd.NaT


def read_crm_direct_logs(
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """Read CRM interactions that were logged directly (not via HARNESS).

    Filters for interactions where call_gt_external_id is NULL (not from HARNESS),
    therapeutic_area is IMMUNOLOGY, and call_date is within the selected range.

    Returns DataFrame with columns: crm_user_id, direct_log_count
    (count of distinct parent call IDs, falling back to call IDs). Returns empty
    DataFrame on any failure.
    """
    try:
        df = _read_crm_commercial_interactions_raw()
        if df.empty:
            return pd.DataFrame()

        if "call_gt_external_id" not in df.columns:
            pass
        else:
            df = df[df["call_gt_external_id"].isna()]

        if "therapeutic_area" not in df.columns:
            logger.warning("therapeutic_area column not found in CRM data")
            return pd.DataFrame()
        df = df[df["therapeutic_area"].str.upper() == "IMMUNOLOGY"]

        if "call_date" not in df.columns:
            logger.warning("call_date column not found in CRM data")
            return pd.DataFrame()
        df["call_date"] = df["call_date"].map(_parse_recorded_call_date)
        df = df[
            (df["call_date"] >= pd.Timestamp(start_dt.date()))
            & (df["call_date"] < pd.Timestamp(end_dt.date()))
        ]

        if df.empty:
            return pd.DataFrame(columns=["crm_user_id", "direct_log_count"])

        if "crm_user_id" not in df.columns or "crm_call_id" not in df.columns:
            logger.warning("crm_user_id or crm_call_id column not found in CRM data")
            return pd.DataFrame()

        parent_ids = (
            df["crm_parent_call_id"]
            if "crm_parent_call_id" in df.columns
            else pd.Series(index=df.index, dtype=object)
        )
        parent_ids = parent_ids.where(
            parent_ids.notna() & (parent_ids.astype(str).str.strip() != "")
        )
        call_ids = df["crm_call_id"].where(
            df["crm_call_id"].notna()
            & (df["crm_call_id"].astype(str).str.strip() != "")
        )
        df["direct_log_interaction_id"] = parent_ids.combine_first(call_ids)
        df = df[df["direct_log_interaction_id"].notna()]
        if df.empty:
            return pd.DataFrame(columns=["crm_user_id", "direct_log_count"])

        result = (
            df.groupby("crm_user_id")["direct_log_interaction_id"]
            .nunique()
            .reset_index()
            .rename(columns={"direct_log_interaction_id": "direct_log_count"})
        )
        return result

    except Exception as e:
        logger.error(f"Error reading CRM direct logs from S3: {e}", exc_info=True)
        return pd.DataFrame()


def read_crm_all_latest_interaction_dates() -> dict[str, str]:
    """Return mapping of normalized HCP MDM ID -> latest interaction date across all TAMs."""
    try:
        df = _read_crm_commercial_interactions_raw()
        if df.empty:
            return {}

        if "mdm_id" not in df.columns:
            return {}

        df["normalized_mdm_id"] = df["mdm_id"].map(_normalize_mdm_id)
        df = df[df["normalized_mdm_id"].notna()]

        if "crm_call_datetime" not in df.columns:
            return {}

        df["_date"] = pd.to_datetime(
            df["crm_call_datetime"], errors="coerce", utc=True
        ).dt.tz_localize(None)

        df = df[df["_date"].notna()]
        if df.empty:
            return {}

        latest = df.groupby("normalized_mdm_id")["_date"].max()
        return {
            mdm_id: dt.strftime("%Y-%m-%d")
            for mdm_id, dt in latest.items()
            if pd.notna(dt)
        }

    except Exception as e:
        logger.error(
            f"Error reading CRM all latest interaction dates: {e}", exc_info=True
        )
        return {}


def read_crm_all_hcp_interaction_history(
    hcp_mdm_id: int | str,
) -> pd.DataFrame:
    """Read raw CRM interaction history for one HCP across all TAMs."""
    target_hcp_mdm_id = _normalize_mdm_id(hcp_mdm_id)
    if not target_hcp_mdm_id:
        logger.warning("hcp_mdm_id not provided, skipping CRM interaction history read")
        return pd.DataFrame()

    try:
        df = _read_crm_commercial_interactions_raw()
        if df.empty:
            return pd.DataFrame()

        if "mdm_id" not in df.columns:
            logger.warning("CRM interaction history data missing mdm_id column")
            return pd.DataFrame()

        df["normalized_mdm_id"] = df["mdm_id"].map(_normalize_mdm_id)
        df = df[df["normalized_mdm_id"] == target_hcp_mdm_id]

        if df.empty:
            return pd.DataFrame()

        if "call_gt_external_id" in df.columns:
            df["extracted_session_id"] = df["call_gt_external_id"].apply(
                _extract_session_id
            )
        else:
            df["extracted_session_id"] = None

        df = df.drop(columns=["normalized_mdm_id"]).drop_duplicates()
        return df.astype(object).where(pd.notna(df), None)

    except Exception as e:
        logger.error(
            f"Error reading CRM all HCP interaction history from S3: {e}",
            exc_info=True,
        )
        return pd.DataFrame()


def read_dim_tam_immunology() -> pd.DataFrame:
    """Read dim_tam.csv from S3 and return IMMUNOLOGY TAMs with ecosystem codes.

    Filters for rows where therapeutic_area_description contains 'immunology'
    (case-insensitive substring match).

    Returns DataFrame with columns: unix_id, ecosystem_code, first_name, last_name.
    Returns empty DataFrame on any failure.
    """
    bucket = os.getenv("AWS_S3_DATA_INGESTION_BUCKET")
    if not bucket:
        logger.warning("AWS_S3_DATA_INGESTION_BUCKET not set, skipping dim_tam read")
        return pd.DataFrame()

    s3_key = "data/structured/processed/dim_tam.csv"

    try:
        s3_client = boto3.client("s3")
        response = s3_client.get_object(Bucket=bucket, Key=s3_key)
        csv_content = response["Body"].read().decode("utf-8")
        df = pd.read_csv(StringIO(csv_content))

        required_cols = {"unix_id", "ecosystem_code", "therapeutic_area_description"}
        if not required_cols.issubset(df.columns):
            missing = required_cols - set(df.columns)
            logger.warning(f"dim_tam.csv missing columns: {missing}")
            return pd.DataFrame()

        df = df[
            df["therapeutic_area_description"]
            .str.lower()
            .str.contains("immunology", na=False)
        ]

        return_cols = ["unix_id", "ecosystem_code", "first_name", "last_name"]
        return_cols = [c for c in return_cols if c in df.columns]
        return df[return_cols].drop_duplicates(subset=["unix_id"])

    except Exception as e:
        logger.error(f"Error reading dim_tam from S3: {e}", exc_info=True)
        return pd.DataFrame()
