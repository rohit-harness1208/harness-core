"""Amazon S3: read links, existence checks, uploads and folder lookups.

The bucket defaults to ``AWS_S3_DATA_INGESTION_BUCKET``. Errors from S3 are
logged and reported as None/False, as the old helpers did.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any

import boto3
from botocore.exceptions import ClientError
from libs.logging.logging import get_logger

from control_plane.config import get_settings

logger = get_logger(__name__)


class S3Storage:
    def __init__(
        self,
        bucket: str | None = None,
        region: str | None = None,
        client: Any = None,
    ) -> None:
        settings = get_settings()
        self.bucket = bucket or settings.storage.data_bucket
        self._region = region or settings.aws.region
        self._client = client

    @cached_property
    def _s3(self):
        return self._client or boto3.client("s3", region_name=self._region)

    def _require_bucket(self) -> str | None:
        if not self.bucket:
            logger.error("No S3 bucket given and AWS_S3_DATA_INGESTION_BUCKET unset")
        return self.bucket

    def presigned_url(self, key: str, expires_in: int = 2 * 60) -> str | None:
        """A temporary GET link to ``key``; None on error."""
        if not self._require_bucket():
            return None
        try:
            return self._s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": key},
                ExpiresIn=expires_in,
            )
        except ClientError as e:
            logger.error("Error generating presigned URL for %s: %s", key, e)
            return None

    def exists(self, key: str) -> bool:
        if not self._require_bucket():
            return False
        try:
            self._s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] != "404":
                logger.error("Error checking object existence for %s: %s", key, e)
            return False

    def upload(
        self, key: str, body: bytes, content_type: str = "application/octet-stream"
    ) -> bool:
        if not self._require_bucket():
            return False
        try:
            self._s3.put_object(
                Bucket=self.bucket, Key=key, Body=body, ContentType=content_type
            )
            return True
        except ClientError as e:
            logger.error("Error uploading object %s: %s", key, e)
            return False

    def put_object(self, **kwargs) -> dict:
        """boto3 ``put_object`` as it is: the same arguments (``Bucket`` is the
        caller's, not this storage's bucket), the same response and the same
        exceptions. For callers that wrote with a raw boto3 S3 client and must
        keep its error handling (analytics extracts and run categories)."""
        return self._s3.put_object(**kwargs)

    def delete_object(self, **kwargs) -> dict:
        """boto3 ``delete_object`` as it is (see ``put_object``)."""
        return self._s3.delete_object(**kwargs)

    def get_object(self, **kwargs) -> dict:
        """boto3 ``get_object`` as it is (see ``put_object``)."""
        return self._s3.get_object(**kwargs)

    def head_object(self, **kwargs) -> dict:
        """boto3 ``head_object`` as it is (see ``put_object``)."""
        return self._s3.head_object(**kwargs)

    def copy_object(self, **kwargs) -> dict:
        """boto3 ``copy_object`` as it is (see ``put_object``)."""
        return self._s3.copy_object(**kwargs)

    def list_objects_v2(self, **kwargs) -> dict:
        """boto3 ``list_objects_v2`` as it is (see ``put_object``)."""
        return self._s3.list_objects_v2(**kwargs)

    def generate_presigned_url(self, *args, **kwargs) -> str:
        """boto3 ``generate_presigned_url`` as it is (see ``put_object``)."""
        return self._s3.generate_presigned_url(*args, **kwargs)

    def get_paginator(self, operation_name: str) -> Any:
        """boto3 ``get_paginator`` as it is (see ``put_object``)."""
        return self._s3.get_paginator(operation_name)

    def find_first(self, prefix: str, suffix: str) -> str | None:
        """The first key under ``prefix`` ending in ``suffix`` (case-insensitive)."""
        if not self._require_bucket():
            return None
        try:
            pages = self._s3.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=prefix
            )
            for page in pages:
                for obj in page.get("Contents", []):
                    if obj["Key"].lower().endswith(suffix.lower()):
                        return obj["Key"]
        except ClientError as e:
            logger.error("Error listing objects under %s: %s", prefix, e)
        return None
