"""
Feature Flag Models

Contains enums and models for feature flag keys and configuration.
"""

from enum import Enum


class FEATURE_FLAG_KEYS(str, Enum):
    """
    Enum containing all feature flag keys used in the application.

    Each value should match the feature flag key configured in the feature flag service (PostHog).
    """

    # Crm CRM Integration
    POST_CALL_CRM_INTEGRATION_ENABLED = "is_post_call_crm_integ_enabled"
    PYTHON_SANDBOX_ENABLED = "is_python_sandbox_enabled"
    SCHEDULED_NOTIFICATIONS_ENABLED = "is_scheduled_notifications_enabled"
