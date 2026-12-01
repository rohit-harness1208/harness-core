"""
Sentry error capture utilities for manual error reporting and context management.
"""

from datetime import datetime, timezone
from typing import Any, Dict, Optional, Union

import sentry_sdk

from libs.logging.logging import (
    app_id_var,
    auth_id_var,
    get_logger,
    request_id_var,
    session_id_var,
    user_id_var,
)

logger = get_logger(__name__)


def _add_logging_context_tags(scope) -> None:
    """Add logging context variables as Sentry tags."""
    # Extract context IDs from logging context variables
    session_id = session_id_var.get("-")
    user_id = user_id_var.get("-")
    request_id = request_id_var.get("-")
    auth_id = auth_id_var.get("-")
    app_id = app_id_var.get("-")

    # Set tags for non-empty context values
    if session_id != "-":
        scope.set_tag("session_id", session_id)
    if user_id != "-":
        scope.set_tag("user_id", user_id)
        # Also set user context for Sentry's user tracking
        scope.set_user({"id": user_id})
    if request_id != "-":
        scope.set_tag("request_id", request_id)
    if auth_id != "-":
        scope.set_tag("auth_id", auth_id)
    if app_id != "-":
        scope.set_tag("app_id", app_id)


def capture_exception(
    exception: Exception,
    tags: Optional[Dict[str, str]] = None,
    contexts: Optional[Dict[str, Dict[str, Any]]] = None,
    extra: Optional[Dict[str, Any]] = None,
    user_info: Optional[Dict[str, str]] = None,
    level: str = "error",
) -> str:
    """
    Capture an exception and send it to Sentry with additional context.

    Args:
        exception: The exception to capture
        tags: Key-value pairs to tag the event
        contexts: Additional context information
        extra: Extra data to include with the event
        user_info: User information (id, email, username, etc.)
        level: Severity level (fatal, error, warning, info, debug)

    Returns:
        Event ID from Sentry
    """
    with sentry_sdk.push_scope() as scope:
        # Set level
        scope.level = level

        # Add logging context variables as tags
        _add_logging_context_tags(scope)

        # Add tags
        if tags:
            for key, value in tags.items():
                scope.set_tag(key, str(value))

        # Add contexts
        if contexts:
            for context_name, context_data in contexts.items():
                scope.set_context(context_name, context_data)

        # Add extra data
        if extra:
            for key, value in extra.items():
                scope.set_extra(key, value)

        # Set user information
        if user_info:
            scope.set_user(user_info)

        # Add breadcrumb for the exception
        add_breadcrumb(
            message=f"Exception occurred: {type(exception).__name__}",
            category="exception",
            level="error",
            data={"exception_message": str(exception)},
        )

        # Capture the exception
        event_id = sentry_sdk.capture_exception(exception)

        logger.debug(f"Exception captured by Sentry with event ID: {event_id}")
        return event_id


def capture_message(
    message: str,
    level: str = "info",
    tags: Optional[Dict[str, str]] = None,
    contexts: Optional[Dict[str, Dict[str, Any]]] = None,
    extra: Optional[Dict[str, Any]] = None,
    user_info: Optional[Dict[str, str]] = None,
) -> str:
    """
    Capture a custom message and send it to Sentry.

    Args:
        message: The message to capture
        level: Severity level (fatal, error, warning, info, debug)
        tags: Key-value pairs to tag the event
        contexts: Additional context information
        extra: Extra data to include with the event
        user_info: User information (id, email, username, etc.)

    Returns:
        Event ID from Sentry
    """
    with sentry_sdk.push_scope() as scope:
        # Set level
        scope.level = level

        # Add logging context variables as tags
        _add_logging_context_tags(scope)

        # Add tags
        if tags:
            for key, value in tags.items():
                scope.set_tag(key, str(value))

        # Add contexts
        if contexts:
            for context_name, context_data in contexts.items():
                scope.set_context(context_name, context_data)

        # Add extra data
        if extra:
            for key, value in extra.items():
                scope.set_extra(key, value)

        # Set user information
        if user_info:
            scope.set_user(user_info)

        # Capture the message
        event_id = sentry_sdk.capture_message(message, level=level)

        logger.debug(f"Message captured by Sentry with event ID: {event_id}")
        return event_id


def add_breadcrumb(
    message: str,
    category: str = "custom",
    level: str = "info",
    data: Optional[Dict[str, Any]] = None,
    timestamp: Optional[datetime] = None,
) -> None:
    """
    Add a breadcrumb to the current Sentry scope.
    Breadcrumbs are used to trace user actions leading up to an error.

    Args:
        message: Breadcrumb message
        category: Category of the breadcrumb (navigation, http, ui, etc.)
        level: Severity level
        data: Additional data for the breadcrumb
        timestamp: When the breadcrumb occurred (defaults to now)
    """
    if timestamp is None:
        timestamp = datetime.now(timezone.utc)

    sentry_sdk.add_breadcrumb(
        message=message,
        category=category,
        level=level,
        data=data or {},
        timestamp=timestamp.timestamp(),
    )

    logger.debug(f"Breadcrumb added: {category} - {message}")


def set_context(name: str, context: Dict[str, Any]) -> None:
    """
    Set context information for the current Sentry scope.

    Args:
        name: Context name
        context: Context data
    """
    sentry_sdk.set_context(name, context)
    logger.debug(f"Context set: {name}")


def set_tag(key: str, value: Union[str, int, float, bool]) -> None:
    """
    Set a tag for the current Sentry scope.

    Args:
        key: Tag key
        value: Tag value
    """
    sentry_sdk.set_tag(key, str(value))
    logger.debug(f"Tag set: {key}={value}")


def set_user(user_info: Dict[str, str]) -> None:
    """
    Set user information for the current Sentry scope.

    Args:
        user_info: User information dict with keys like id, email, username, ip_address
    """
    sentry_sdk.set_user(user_info)
    logger.debug(f"User set: {user_info.get('id', 'unknown')}")


def capture_workflow_error(
    error: Exception,
    session_id: str,
    run_id: Optional[str] = None,
    user_id: Optional[str] = None,
    workflow_step: Optional[str] = None,
    additional_context: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Specialized function for capturing workflow-related errors.

    Args:
        error: The exception that occurred
        session_id: Session identifier
        run_id: Run identifier (optional)
        user_id: User identifier (optional)
        workflow_step: Current workflow step (optional)
        additional_context: Additional context data (optional)

    Returns:
        Event ID from Sentry
    """
    tags = {
        "error_type": "workflow_error",
        "session_id": session_id,
    }

    if run_id:
        tags["run_id"] = run_id

    if workflow_step:
        tags["workflow_step"] = workflow_step

    contexts = {
        "workflow": {
            "session_id": session_id,
            "run_id": run_id,
            "workflow_step": workflow_step,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    }

    if additional_context:
        contexts["workflow"].update(additional_context)

    user_info = {"id": user_id} if user_id else None

    return capture_exception(
        exception=error,
        tags=tags,
        contexts=contexts,
        user_info=user_info,
        level="error",
    )


def capture_processor_error(
    error: Exception,
    processor_name: str,
    queue_name: Optional[str] = None,
    message_id: Optional[str] = None,
    component: Optional[str] = None,
    additional_context: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Specialized function for capturing SQS processor errors.

    Provides a consistent tagging schema across all background processors so
    errors can be grouped/filtered by processor, queue, and message in Sentry.

    Args:
        error: The exception that occurred
        processor_name: Name of the processor (e.g. "DataIngestionProcessor")
        queue_name: SQS queue name or URL (optional)
        message_id: SQS message ID being processed (optional)
        component: Logical sub-component where the error occurred (optional)
        additional_context: Additional context data (optional)

    Returns:
        Event ID from Sentry
    """
    tags = {
        "error_type": "processor_error",
        "processor_name": processor_name,
    }

    if queue_name:
        tags["queue_name"] = queue_name
    if component:
        tags["component"] = component

    contexts = {
        "processor": {
            "processor_name": processor_name,
            "queue_name": queue_name,
            "message_id": message_id,
            "component": component,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    }

    if additional_context:
        contexts["processor"].update(additional_context)

    return capture_exception(
        exception=error,
        tags=tags,
        contexts=contexts,
        level="error",
    )


def capture_api_error(
    error: Exception,
    endpoint: str,
    method: str,
    status_code: int,
    user_id: Optional[str] = None,
    request_id: Optional[str] = None,
    additional_context: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Specialized function for capturing API-related errors.

    Args:
        error: The exception that occurred
        endpoint: API endpoint path
        method: HTTP method
        status_code: HTTP status code
        user_id: User identifier (optional)
        request_id: Request identifier (optional)
        additional_context: Additional context data (optional)

    Returns:
        Event ID from Sentry
    """
    tags = {
        "error_type": "api_error",
        "endpoint": endpoint,
        "method": method,
        "status_code": str(status_code),
    }

    if request_id:
        tags["request_id"] = request_id

    contexts = {
        "api": {
            "endpoint": endpoint,
            "method": method,
            "status_code": status_code,
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    }

    if additional_context:
        contexts["api"].update(additional_context)

    user_info = {"id": user_id} if user_id else None

    return capture_exception(
        exception=error,
        tags=tags,
        contexts=contexts,
        user_info=user_info,
        level="error",
    )
