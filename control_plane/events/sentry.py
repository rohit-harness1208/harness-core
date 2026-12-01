"""Sentry helpers for core and client packs (packs get them through sdk):
report a message with the logging context's tags, and carry the current trace
on an SQS message's attributes.

Copied from ``libs/sentry/capture.py`` (``capture_message`` and its
``_add_logging_context_tags``) and ``libs/sentry/trace_propagation.py``
(``inject_sentry_trace_into_sqs_attributes``). Unchanged: same tags (read from
the same ``libs.logging`` context variables), same trace headers, and the same
logger names, so log lines are unchanged. The consumer side
(``extract_sentry_trace_from_sqs_message``) stays in ``libs.sentry``: no core
caller.
"""

from typing import Any, Dict, Optional

import sentry_sdk
from libs.logging.logging import (
    app_id_var,
    auth_id_var,
    get_logger,
    request_id_var,
    session_id_var,
    user_id_var,
)

# The old modules' logger names, so their debug lines are unchanged.
_capture_logger = get_logger("libs.sentry.capture")
_trace_logger = get_logger("libs.sentry.trace_propagation")

SENTRY_TRACE_ATTR = "sentry-trace"
BAGGAGE_ATTR = "baggage"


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

        _capture_logger.debug(f"Message captured by Sentry with event ID: {event_id}")
        return event_id


def inject_sentry_trace_into_sqs_attributes(
    attrs: Optional[Dict[str, Dict[str, str]]] = None,
) -> Dict[str, Dict[str, str]]:
    """Add ``sentry-trace`` and ``baggage`` to SQS MessageAttributes.

    Args:
        attrs: Existing SQS MessageAttributes dict (or None).

    Returns:
        A new dict containing the original attributes plus the Sentry trace
        headers. The input dict is not mutated. If there is no active trace
        context the attributes are returned unchanged.
    """
    result: Dict[str, Dict[str, str]] = dict(attrs) if attrs else {}

    try:
        traceparent = sentry_sdk.get_traceparent()
        baggage = sentry_sdk.get_baggage()

        if traceparent:
            result[SENTRY_TRACE_ATTR] = {
                "StringValue": traceparent,
                "DataType": "String",
            }
        if baggage:
            result[BAGGAGE_ATTR] = {
                "StringValue": baggage,
                "DataType": "String",
            }
    except Exception as e:
        # Never let tracing instrumentation break message publishing.
        _trace_logger.debug("Failed to inject Sentry trace into SQS attributes: %s", e)

    return result


__all__ = ["capture_message", "inject_sentry_trace_into_sqs_attributes"]
