#!/usr/bin/env python3
"""
Users Analytics Extractor

Extracts and processes user data from Cognito for analytics.

Copied from ``processors/analytics_processors/users_analytics_extractor.py``.
Changes: the region and user pool come from Settings (``aws.region``,
``auth.cognito.user_pool_id``, raw as the old ``COGNITO_USER_POOL_ID`` read).
Kept as-is (choice A5): it lists the Cognito pool with boto3 for every client,
including one that signs in through Azure AD (logged as a bug to review);
routing it through the client's identity connector would change that.
"""

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import boto3
from botocore.exceptions import ClientError
from libs.logging.logging import get_logger

from control_plane.config import get_settings

logger = get_logger(__name__)


class UsersAnalyticsExtractor:
    """Extracts user analytics data from Cognito User Pool."""

    def __init__(self, region: str = None):
        """
        Initialize the users extractor.

        Args:
            region: AWS region, defaults to AWS_REGION env var
        """
        settings = get_settings()
        self.region = region or settings.aws.region
        self.cognito_user_pool_id = settings.auth.cognito.user_pool_id
        self.cognito_client = boto3.client("cognito-idp", region_name=self.region)

        if not self.cognito_user_pool_id:
            raise ValueError("COGNITO_USER_POOL_ID environment variable not set")

    def get_time_range(self, hours: int = 1) -> tuple:
        """Get timestamp range for filtering (last N hours) with 15-minute buffer."""
        now = datetime.now(timezone.utc)
        # Add 15-minute buffer to avoid missing late-arriving data
        end_time = now - timedelta(minutes=15)
        start_time = end_time - timedelta(hours=hours)
        logger.info(
            f"Time range filter (with 15min buffer): {start_time} to {end_time}"
        )
        return start_time, end_time

    def clean_string(self, value: Any) -> str:
        """Clean string values to prevent CSV issues."""
        if value is None:
            return ""
        str_value = str(value)
        # Replace commas with spaces and newlines/carriage returns with spaces
        cleaned = re.sub(r"[,\r\n]+", " ", str_value)
        # Remove extra whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def calculate_duration_seconds(self, created_at: Any, updated_at: Any) -> str:
        """Calculate duration between created_at and updated_at in seconds."""
        if not created_at or not updated_at:
            return ""

        try:
            # For datetime objects from Cognito
            if hasattr(created_at, "timestamp") and hasattr(updated_at, "timestamp"):
                duration = updated_at.timestamp() - created_at.timestamp()
                return str(round(duration, 2))

            return ""

        except (ValueError, TypeError, AttributeError):
            return ""

    def extract_data(self, last_hours: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Extract user data from Cognito User Pool.

        Args:
            last_hours: Number of hours to look back, None for all users

        Returns:
            List of processed user data
        """
        if last_hours:
            logger.info(f"Extracting user data from Cognito (last {last_hours} hours)")
            start_time, end_time = self.get_time_range(last_hours)
        else:
            logger.info("Extracting all user data from Cognito")
            start_time, end_time = None, None

        users_data = []

        try:
            paginator = self.cognito_client.get_paginator("list_users")
            page_iterator = paginator.paginate(UserPoolId=self.cognito_user_pool_id)

            total_users = 0
            filtered_users = 0
            for page in page_iterator:
                for user in page["Users"]:
                    total_users += 1

                    # Check time filter if specified
                    user_created = user.get("UserCreateDate")
                    if last_hours and user_created:
                        if user_created < start_time or user_created > end_time:
                            continue

                    filtered_users += 1

                    # Extract user attributes
                    attributes = {
                        attr["Name"]: attr["Value"]
                        for attr in user.get("Attributes", [])
                    }

                    # Extract provider_user_id from identities or custom attribute
                    provider_user_id = self._extract_provider_user_id(attributes)

                    user_data = {
                        "user_id": attributes.get("sub", ""),
                        "email": attributes.get("email", ""),
                        "email_verified": attributes.get(
                            "email_verified", "false"
                        ).lower()
                        == "true",
                        "groups": attributes.get("custom:groups", ""),
                        "provider_user_id": provider_user_id or "",
                        "created_at": (
                            user.get("UserCreateDate", "").isoformat()
                            if user.get("UserCreateDate")
                            else ""
                        ),
                        "duration_seconds": self.calculate_duration_seconds(
                            user.get("UserCreateDate", ""),
                            user.get("UserLastModifiedDate", ""),
                        ),
                    }

                    users_data.append(user_data)

            if last_hours:
                logger.info(
                    f"Extracted {filtered_users} users from last {last_hours} hours (out of {total_users} total)"
                )
            else:
                logger.info(f"Extracted {total_users} users")

            return users_data

        except ClientError as e:
            logger.error(f"Error extracting user data: {e}")
            return []

    def _extract_provider_user_id(self, attributes: Dict[str, str]) -> Optional[str]:
        """Extract provider_user_id from user attributes."""
        provider_user_id = None
        identities_str = attributes.get("identities")

        if identities_str:
            try:
                identities = json.loads(identities_str)
                if identities and len(identities) > 0:
                    provider_user_id = identities[0].get("userId")
            except (json.JSONDecodeError, KeyError, IndexError):
                provider_user_id = attributes.get("custom:provider_user_id")
        else:
            provider_user_id = attributes.get("custom:provider_user_id")

        return provider_user_id

    def get_fieldnames(self) -> List[str]:
        """Get CSV fieldnames for user data."""
        return [
            "user_id",
            "email",
            "email_verified",
            "groups",
            "provider_user_id",
            "created_at",
            "duration_seconds",
        ]
