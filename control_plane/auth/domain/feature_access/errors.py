"""Feature access errors: an :class:`~libs.commons.api_error.ApiError`, so the
app-level ``api_error_handler`` renders them (``error: {code, message, ...}``).

Copied from ``libs/feature_access/errors.py`` (still an ``ApiError`` of
``libs.commons.api_error``, which the app's error handler renders).
"""

from libs.commons.api_error import ApiError


class FeatureAccessError(ApiError):
    """Raised by the feature access services and routes."""


class DuplicateRow(Exception):
    """A write lost a unique-constraint race (the repository's translation of
    ``sqlalchemy``'s ``IntegrityError``, which the old services caught)."""
