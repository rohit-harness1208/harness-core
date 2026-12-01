import os
from pathlib import Path

import boto3
import dotenv
from botocore.exceptions import ClientError

from libs.logging.logging import get_logger

dotenv.load_dotenv()
logger = get_logger(__name__)

s3 = boto3.client("s3")
AWS_S3_DATA_INGESTION_BUCKET = os.getenv("AWS_S3_DATA_INGESTION_BUCKET")


def _read_local_etag(etag_path: str) -> str | None:
    """Read ETag from local file."""
    try:
        with open(etag_path, "r") as f:
            return f.read().strip()
    except FileNotFoundError:
        return None


def _write_local_etag(etag_path: str, etag: str) -> None:
    """Write ETag to local file atomically."""
    tmp = etag_path + ".tmp"
    with open(tmp, "w") as f:
        f.write(etag)
    os.replace(tmp, etag_path)


def fetch_if_changed(
    bucket: str,
    key: str,
    out_path: str,
    etag_path: str | None = None,
) -> bool:
    """
    Downloads s3://bucket/key to out_path only if the ETag changed.
    Stores the current ETag in etag_path (defaults to out_path + '.etag').
    Returns True if a new file was downloaded, False if not modified.
    """
    if etag_path is None:
        etag_path = out_path + ".etag"

    prev_etag = _read_local_etag(etag_path)

    try:
        # Conditional GET: if ETag matches, S3 will reply 304 and boto3 raises ClientError.
        params = {"Bucket": bucket, "Key": key}
        if prev_etag:
            params["IfNoneMatch"] = prev_etag

        resp = s3.get_object(**params)  # 200 if changed/new

        # Ensure output directory exists
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        # Stream to disk atomically
        tmp = out_path + ".tmp"
        with open(tmp, "wb") as f:
            for chunk in resp["Body"].iter_chunks(chunk_size=8 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
        os.replace(tmp, out_path)

        # Update local ETag (S3 returns quoted ETag, keep as-is)
        current_etag = resp.get("ETag")
        if current_etag:
            _write_local_etag(etag_path, current_etag)

        logger.debug(f"Downloaded updated file: s3://{bucket}/{key} -> {out_path}")
        return True

    except ClientError as e:
        code = e.response.get("Error", {}).get("Code")
        if code == "304":
            # Not modified since last ETag; nothing to do
            logger.debug(f"File unchanged: s3://{bucket}/{key}")
            return False
        elif code in ("NoSuchKey", "404"):
            logger.warning(f"File not found: s3://{bucket}/{key}")
            raise FileNotFoundError(f"s3://{bucket}/{key} not found") from e
        else:
            logger.error(f"S3 error downloading {bucket}/{key}: {e}")
            raise


def _list_s3_files(bucket: str, prefix: str, file_extension: str = ".csv") -> list[str]:
    """
    List files in S3 bucket with given prefix and extension.

    Args:
        bucket: S3 bucket name
        prefix: S3 key prefix
        file_extension: File extension to filter by

    Returns:
        List of file keys (relative to prefix)
    """
    try:
        paginator = s3.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(Bucket=bucket, Prefix=prefix)

        files = []
        for page in page_iterator:
            if "Contents" in page:
                for obj in page["Contents"]:
                    key = obj["Key"]
                    # Get filename relative to prefix
                    if key.startswith(prefix) and key.endswith(file_extension):
                        filename = key[len(prefix) :].lstrip("/")
                        if (
                            filename and "/" not in filename
                        ):  # Only direct files, no subdirectories
                            files.append(filename)

        return files

    except Exception as e:
        logger.error(f"Error listing S3 files: {e}")
        return []


def sync_user_data(user_id: str, bucket: str = AWS_S3_DATA_INGESTION_BUCKET) -> Path:
    """
    Sync user-specific data from S3 to local cache.
    Downloads all CSV files only if they have changed (using ETags).

    Args:
        user_id: User ID for data path
        bucket: S3 bucket name

    Returns:
        Path to local data directory
    """
    # Local cache path
    local_data_path = Path(f"./data/structured/processed/filtered/{user_id}/data")
    local_data_path.mkdir(parents=True, exist_ok=True)

    # Also create unstructured data path
    local_unstructured_path = Path("./data/unstructured")
    local_unstructured_path.mkdir(parents=True, exist_ok=True)

    # S3 key prefix (includes data/ prefix to match S3 structure)
    s3_prefix = f"data/structured/processed/filtered/{user_id}/data"
    unstructured_s3_prefix = "data/unstructured"

    # Dynamically discover CSV files in S3
    logger.debug(
        f"Discovering CSV files for user {user_id} in s3://{bucket}/{s3_prefix}"
    )
    csv_files = _list_s3_files(bucket, s3_prefix, ".csv")

    # Also discover files in unstructured data
    logger.debug(
        f"Discovering unstructured files in s3://{bucket}/{unstructured_s3_prefix}"
    )
    unstructured_files = _list_s3_files(bucket, unstructured_s3_prefix, ".json")

    if not csv_files and not unstructured_files:
        logger.warning(f"No files found for user {user_id} in s3://{bucket}")
        return local_data_path

    logger.debug(f"Found {len(csv_files)} CSV files for user {user_id}: {csv_files}")
    logger.debug(
        f"Found {len(unstructured_files)} unstructured files: {unstructured_files}"
    )

    files_updated = []
    files_synced = []

    # Sync CSV files
    for csv_file in csv_files:
        s3_key = f"{s3_prefix}/{csv_file}"
        local_file_path = str(local_data_path / csv_file)

        try:
            updated = fetch_if_changed(
                bucket=bucket, key=s3_key, out_path=local_file_path
            )

            files_synced.append(csv_file)
            if updated:
                files_updated.append(csv_file)

        except FileNotFoundError:
            logger.warning(f"CSV file not found in S3: {csv_file} for user {user_id}")
            continue
        except Exception as e:
            logger.error(f"Error syncing {csv_file} for user {user_id}: {e}")
            continue

    # Sync unstructured files
    for unstructured_file in unstructured_files:
        s3_key = f"{unstructured_s3_prefix}/{unstructured_file}"
        local_file_path = str(local_unstructured_path / unstructured_file)

        try:
            updated = fetch_if_changed(
                bucket=bucket, key=s3_key, out_path=local_file_path
            )

            files_synced.append(unstructured_file)
            if updated:
                files_updated.append(unstructured_file)

        except FileNotFoundError:
            logger.warning(f"Unstructured file not found in S3: {unstructured_file}")
            continue
        except Exception as e:
            logger.error(f"Error syncing {unstructured_file}: {e}")
            continue

    if files_updated:
        logger.debug(f"Updated {len(files_updated)} files: {files_updated}")
    else:
        logger.debug(f"All {len(files_synced)} files up to date")

    total_files = len(csv_files) + len(unstructured_files)
    logger.debug(
        f"Sync complete: {len(files_synced)}/{total_files} files available locally"
    )

    return local_data_path


def ensure_data_available(
    user_id: str, bucket: str = AWS_S3_DATA_INGESTION_BUCKET
) -> bool:
    """
    Ensure user data is available locally, syncing from S3 if needed.

    Args:
        user_id: User ID
        bucket: S3 bucket name

    Returns:
        True if data is available, False if no data found
    """
    try:
        data_path = sync_user_data(user_id, bucket)

        # Check if any CSV files exist locally
        csv_files = list(data_path.glob("*.csv"))

        if csv_files:
            logger.debug(f"Found {len(csv_files)} CSV files for user {user_id}")
            return True
        else:
            logger.warning(f"No CSV files found locally for user {user_id}")
            return False

    except Exception as e:
        logger.error(f"Error ensuring data availability for user {user_id}: {e}")
        return False


POLARIS_CSV_FILES = [
    "dim_hcp.csv",
    "dim_site.csv",
    "dim_tam.csv",
    "fact_hcp_interactions.csv",
    "fact_nba.csv",
    "fact_sales.csv",
]

# S3 prefix for the combined (unfiltered) polaris data
POLARIS_S3_PREFIX = "data/structured/processed"

# Local cache path for polaris data
POLARIS_LOCAL_PATH = Path("./data/structured/processed/polaris")


def sync_polaris_data(bucket: str = AWS_S3_DATA_INGESTION_BUCKET) -> Path:
    """
    Sync the combined (all-TAM) structured data from S3 to a local polaris cache.

    Downloads from s3://<bucket>/data/structured/processed/*.csv
    (the unfiltered root, not filtered/<user_id>/) to:
        ./data/structured/processed/polaris/

    Uses ETag-based conditional downloads — only re-downloads files that changed.

    Returns:
        Path to the local polaris data directory.
    """
    POLARIS_LOCAL_PATH.mkdir(parents=True, exist_ok=True)

    files_updated: list[str] = []
    files_synced: list[str] = []

    for csv_file in POLARIS_CSV_FILES:
        s3_key = f"{POLARIS_S3_PREFIX}/{csv_file}"
        local_file_path = str(POLARIS_LOCAL_PATH / csv_file)

        try:
            updated = fetch_if_changed(
                bucket=bucket,
                key=s3_key,
                out_path=local_file_path,
            )
            files_synced.append(csv_file)
            if updated:
                files_updated.append(csv_file)
        except FileNotFoundError:
            logger.warning(f"Polaris CSV not found in S3: {s3_key}")
        except Exception as e:
            logger.error(f"Error syncing polaris file {csv_file}: {e}")

    if files_updated:
        logger.info(f"[polaris] Updated {len(files_updated)} files: {files_updated}")
    else:
        logger.debug(f"[polaris] All {len(files_synced)} files up to date")

    return POLARIS_LOCAL_PATH


def ensure_polaris_data_available(bucket: str = AWS_S3_DATA_INGESTION_BUCKET) -> bool:
    """
    Ensure the combined polaris CSV data is available locally, syncing from S3 if needed.

    Returns:
        True if at least one CSV file is available locally, False otherwise.
    """
    try:
        data_path = sync_polaris_data(bucket)
        csv_files = list(data_path.glob("*.csv"))
        if csv_files:
            logger.debug(f"[polaris] {len(csv_files)} CSV files available locally")
            return True
        logger.warning("[polaris] No CSV files found locally after sync")
        return False
    except Exception as e:
        logger.error(f"[polaris] Error ensuring data availability: {e}")
        return False


# --- Example usage ---
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        user_id = sys.argv[1]
    else:
        user_id = "test_user"

    print(f"Syncing data for user: {user_id}")

    try:
        data_path = sync_user_data(user_id)
        print(f"Data synced to: {data_path}")

        # List downloaded files
        csv_files = list(data_path.glob("*.csv"))
        if csv_files:
            print(f"Available CSV files: {[f.name for f in csv_files]}")
        else:
            print("No CSV files found")

    except Exception as e:
        print(f"Error: {e}")
