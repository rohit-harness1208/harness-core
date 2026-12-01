"""
Analytics utility functions for loading and managing analytics-related data.
"""

import os
from typing import Dict, List

from libs.logging.logging import get_logger
from libs.tenant_contract.registry import get_user_seeder_provider

logger = get_logger(__name__)


def _get_all_user_data() -> Dict[str, Dict]:
    tenant_id = os.getenv("TENANT_NAME", "")
    if not tenant_id:
        return {}
    return get_user_seeder_provider(tenant_id).get_all_user_data()


def load_analytics_email_list() -> List[str]:
    """
    Load analytics email list from user seeder.
    Returns list of email addresses for pilot users.

    Returns:
        List of email addresses from user data
    """
    all_user_data = _get_all_user_data()

    emails = [
        user_data.get("email")
        for user_data in all_user_data.values()
        if user_data.get("email")
    ]

    if not emails:
        logger.warning(
            "No emails found in user seeder. Analytics filtering will not work correctly."
        )
    else:
        logger.info(
            f"Loaded {len(emails)} email addresses from user seeder for analytics filtering"
        )

    return emails


def load_analytics_user_ids() -> List[str]:
    """
    Load analytics user IDs (Cognito sub) from user seeder.
    Returns list of user IDs for pilot users.

    Returns:
        List of user IDs (Cognito sub) from user data
    """
    all_user_data = _get_all_user_data()

    user_ids = [
        user_data.get("userId")
        for user_data in all_user_data.values()
        if user_data.get("userId")
    ]

    if not user_ids:
        logger.warning(
            "No user IDs found in user seeder. Analytics filtering will not work correctly."
        )
    else:
        logger.info(
            f"Loaded {len(user_ids)} user IDs from user seeder for analytics filtering"
        )

    return user_ids


def load_analytics_tam_mapping() -> Dict[str, Dict]:
    """
    Load complete user mapping with email, userId, and other metadata.
    Useful when you need both email and userId together.

    Returns:
        Dictionary mapping unix_id to complete user metadata
    """
    all_user_data = _get_all_user_data()

    complete_user_data = {
        key: value
        for key, value in all_user_data.items()
        if value.get("email") and value.get("userId")
    }

    if not complete_user_data:
        logger.warning("No complete user data (email + userId) found in seeder.")
    else:
        logger.info(
            f"Loaded {len(complete_user_data)} complete user records for analytics"
        )

    return complete_user_data
