import os
from typing import Optional

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()

AWS_REGION = os.getenv("AWS_REGION")
DEFAULT_S3_BUCKET_NAME = os.getenv("AWS_S3_DATA_INGESTION_BUCKET")


def get_s3_client(region: Optional[str] = None):
    """
    Get S3 client with optional region override

    :param region: AWS region, defaults to AWS_REGION env var
    :return: boto3 S3 client
    """
    return boto3.client("s3", region_name=region or AWS_REGION)


def generate_presigned_url(
    object_key: str,
    bucket_name: Optional[str] = None,
    expiration: int = 2 * 60,  ## 2 min expiry
    region: Optional[str] = None,
) -> Optional[str]:
    """
    Generate a presigned URL to share an S3 object

    :param object_key: S3 object key
    :param bucket_name: S3 bucket name, defaults to S3_BUCKET_NAME env var
    :param expiration: Time in seconds for the presigned URL to remain valid
    :param region: AWS region, defaults to AWS_REGION env var
    :return: Presigned URL as string. If error, returns None.
    """
    bucket = bucket_name or DEFAULT_S3_BUCKET_NAME
    if not bucket:
        print("Error: No bucket name provided and S3_BUCKET_NAME env var not set")
        return None

    s3_client = get_s3_client(region)

    try:
        response = s3_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": object_key},
            ExpiresIn=expiration,
        )
    except ClientError as e:
        print(f"Error generating presigned URL: {e}")
        return None

    return response


def check_object_exists(
    object_key: str, bucket_name: Optional[str] = None, region: Optional[str] = None
) -> bool:
    """
    Check if an object exists in S3

    :param object_key: S3 object key
    :param bucket_name: S3 bucket name, defaults to S3_BUCKET_NAME env var
    :param region: AWS region, defaults to AWS_REGION env var
    :return: True if object exists, False otherwise
    """
    bucket = bucket_name or DEFAULT_S3_BUCKET_NAME
    if not bucket:
        print("Error: No bucket name provided and S3_BUCKET_NAME env var not set")
        return False

    s3_client = get_s3_client(region)

    try:
        s3_client.head_object(Bucket=bucket, Key=object_key)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] == "404":
            return False
        else:
            print(f"Error checking object existence: {e}")
            return False


def upload_object(
    object_key: str,
    body: bytes,
    content_type: str = "application/octet-stream",
    bucket_name: Optional[str] = None,
    region: Optional[str] = None,
) -> bool:
    """
    Upload bytes to an S3 object.

    :param object_key: S3 object key
    :param body: Raw bytes to upload
    :param content_type: MIME type of the object (e.g. "image/png")
    :param bucket_name: S3 bucket name, defaults to DEFAULT_S3_BUCKET_NAME env var
    :param region: AWS region, defaults to AWS_REGION env var
    :return: True on success, False on error
    """
    bucket = bucket_name or DEFAULT_S3_BUCKET_NAME
    if not bucket:
        print(
            "Error: No bucket name provided and AWS_S3_DATA_INGESTION_BUCKET env var not set"
        )
        return False

    s3_client = get_s3_client(region)

    try:
        s3_client.put_object(
            Bucket=bucket,
            Key=object_key,
            Body=body,
            ContentType=content_type,
        )
        return True
    except ClientError as e:
        print(f"Error uploading object {object_key}: {e}")
        return False


def find_pdf_in_folder(
    folder_path: str,
    base_path: str = "data/unstructured/processed",
    bucket_name: Optional[str] = None,
    region: Optional[str] = None,
) -> Optional[str]:
    """
    Find a PDF file in an S3 folder

    :param folder_path: Folder path relative to base_path
    :param base_path: Base path prefix, defaults to "data/unstructured/processed"
    :param bucket_name: S3 bucket name, defaults to DEFAULT_S3_BUCKET_NAME env var
    :param region: AWS region, defaults to AWS_REGION env var
    :return: Full S3 object key of the PDF file, or None if not found
    """
    bucket = bucket_name or DEFAULT_S3_BUCKET_NAME
    if not bucket:
        print(
            "Error: No bucket name provided and DEFAULT_S3_BUCKET_NAME env var not set"
        )
        return None

    s3_client = get_s3_client(region)

    # Create the full prefix for the folder
    prefix = f"{base_path.rstrip('/')}/{folder_path.strip('/')}/"

    try:
        # List objects in the folder
        paginator = s3_client.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(Bucket=bucket, Prefix=prefix)

        for page in page_iterator:
            if "Contents" in page:
                for obj in page["Contents"]:
                    object_key = obj["Key"]
                    # Check if this is a PDF file
                    if object_key.lower().endswith(".pdf"):
                        return object_key

        print(f"No PDF file found in folder: {prefix}")
        return None

    except ClientError as e:
        print(f"Error listing objects in folder {prefix}: {e}")
        return None


def find_and_generate_pdf_presigned_url(
    folder_path: str,
    base_path: str = "data/unstructured/processed",
    bucket_name: Optional[str] = None,
    expiration: int = 3600,
    region: Optional[str] = None,
) -> Optional[str]:
    """
    Find a PDF file in an S3 folder and generate a presigned URL for it

    :param folder_path: Folder path relative to base_path
    :param base_path: Base path prefix, defaults to "data/unstructured/processed"
    :param bucket_name: S3 bucket name, defaults to DEFAULT_S3_BUCKET_NAME env var
    :param expiration: Time in seconds for the presigned URL to remain valid
    :param region: AWS region, defaults to AWS_REGION env var
    :return: Presigned URL as string. If error or no PDF found, returns None.
    """
    # Find the PDF file in the folder
    pdf_object_key = find_pdf_in_folder(folder_path, base_path, bucket_name, region)

    if not pdf_object_key:
        return None

    # Generate presigned URL for the found PDF
    return generate_presigned_url(pdf_object_key, bucket_name, expiration, region)
