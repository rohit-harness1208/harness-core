"""Copied from ``integrations/services/post_call_export/helpers/utils.py``.
Changes: ``AWS_S3_DATA_INGESTION_BUCKET`` comes from Settings
``storage.data_bucket`` (same default).
"""

import io

import boto3
import pandas as pd
from botocore.exceptions import ClientError

from control_plane.config import get_settings


def sanitize_id(id: str):
    """
    Sanitize ID by removing .0 suffix.

    Args:
        id: ID string to sanitize (can be None)

    Returns:
        Sanitized ID string, or empty string if input is None
    """
    if id is None:
        return ""
    return str(id).replace(".0", "")


async def download_csv_from_s3(s3_key: str) -> pd.DataFrame:
    """
    Download and parse CSV file from S3.

    Args:
        s3_key: S3 object key

    Returns:
        Pandas DataFrame with CSV data
    """
    try:
        s3_client = boto3.client("s3")
        # Default only when unset (os.getenv's default); blank is used as-is.
        bucket_name = get_settings().storage.data_bucket
        if bucket_name is None:
            bucket_name = "aws-s3-dev-gene-harness-data-ingestion-bucket"

        response = s3_client.get_object(Bucket=bucket_name, Key=s3_key)
        csv_content = response["Body"].read().decode("utf-8")

        # Parse CSV into DataFrame
        df = pd.read_csv(io.StringIO(csv_content))

        return df

    except ClientError as e:
        error_code = e.response["Error"]["Code"]
        if error_code == "NoSuchKey":
            return pd.DataFrame()
        else:
            raise

    except Exception:
        raise
