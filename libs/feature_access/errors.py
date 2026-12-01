"""Feature access errors: an :class:`~libs.commons.api_error.ApiError`, so the
app-level ``api_error_handler`` renders them (``error: {code, message, ...}``)."""

from libs.commons.api_error import ApiError


class FeatureAccessError(ApiError):
    """Raised by the feature access services and routes."""
