"""
SES email infrastructure — pure sending mechanics only.

This module is tenant-agnostic. It handles:
  - building the boto3 SES v2 client from environment credentials
  - constructing a recipient email address from a unix_id + domain

Everything else is tenant-owned and lives elsewhere:
  - email config (sender, recipients, URLs)  -> NotificationProvider.get_email_config()
  - email copy (subject, body, HTML)         -> NotificationProvider.get_email_template()
"""

from __future__ import annotations

import os
import re
from typing import Any

import boto3

from libs.logging.logging import get_logger

logger = get_logger(__name__)

SAFE_UNIX_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def build_auto_access_recipient_email(
    unix_id: Any, recipient_email_domain: str
) -> str | None:
    """Build a ``unix_id@domain`` email address from a unix ID and domain.

    Returns None if *unix_id* is empty, already contains ``@``, contains
    unsafe characters, or if *recipient_email_domain* is empty.
    """
    normalized = str(unix_id or "").strip().lower()
    if not normalized or "@" in normalized:
        return None
    if not SAFE_UNIX_ID_RE.fullmatch(normalized):
        return None
    if not recipient_email_domain:
        return None
    return f"{normalized}@{recipient_email_domain}"


def get_ses_client():
    """Create a boto3 SES v2 client using env-var credentials and region.

    Region comes from ``SES_AWS_REGION``, falling back to ``AWS_REGION``; if
    neither is set, boto3 falls back to its own resolution chain
    (``AWS_DEFAULT_REGION``, ``~/.aws/config``, instance metadata). Explicit
    key/secret are used when ``SES_AWS_ACCESS_KEY_ID`` and
    ``SES_AWS_SECRET_ACCESS_KEY`` are set; otherwise the default credential
    chain (IAM role, instance profile, etc.) is used.
    """
    ses_key = os.getenv("SES_AWS_ACCESS_KEY_ID")
    ses_secret = os.getenv("SES_AWS_SECRET_ACCESS_KEY")
    ses_region = os.getenv("SES_AWS_REGION") or os.getenv("AWS_REGION") or None
    if ses_key and ses_secret:
        return boto3.client(
            "sesv2",
            region_name=ses_region,
            aws_access_key_id=ses_key,
            aws_secret_access_key=ses_secret,
        )
    return boto3.client("sesv2", region_name=ses_region)
