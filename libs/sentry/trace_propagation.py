"""
Distributed tracing helpers for propagating Sentry trace context across SQS.

SQS is an asynchronous boundary, so Sentry cannot automatically link a producer
trace (e.g. an API request) to the consumer trace (a processor handling the
message). We propagate the trace manually by carrying the ``sentry-trace`` and
``baggage`` headers in SQS message attributes:

- Producers call :func:`inject_sentry_trace_into_sqs_attributes` to add the
  current trace context to a message's ``MessageAttributes``.
- Consumers call :func:`extract_sentry_trace_from_sqs_message` to recover those
  headers and pass them to ``sentry_sdk.continue_trace`` so the consumer
  transaction joins the same trace.
"""

from typing import Any, Dict, Optional

import sentry_sdk

from libs.logging.logging import get_logger

logger = get_logger(__name__)

SENTRY_TRACE_ATTR = "sentry-trace"
BAGGAGE_ATTR = "baggage"


def _get_string_value(attr: Any) -> Optional[str]:
    """Extract the string value from an SQS message attribute.

    The attribute may be a plain dict (raw boto3 response) or a
    ``MessageAttributeValue`` dataclass (aws_sqs_consumer library).
    """
    if isinstance(attr, dict):
        return attr.get("StringValue") or attr.get("stringValue")
    return getattr(attr, "StringValue", None) or getattr(attr, "stringValue", None)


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
        logger.debug("Failed to inject Sentry trace into SQS attributes: %s", e)

    return result


def extract_sentry_trace_from_sqs_message(message: Any) -> Dict[str, str]:
    """Recover Sentry trace headers from an SQS message.

    Handles both the ``aws_sqs_consumer.Message`` object (attribute access via
    ``message.MessageAttributes``) and the raw boto3 dict shape
    (``message["MessageAttributes"]``).

    Args:
        message: An SQS message object or dict.

    Returns:
        A headers dict suitable for ``sentry_sdk.continue_trace``. Empty when no
        trace context is present (the consumer then starts a fresh trace).
    """
    headers: Dict[str, str] = {}

    try:
        attrs = None
        if hasattr(message, "MessageAttributes"):
            attrs = getattr(message, "MessageAttributes", None)
        elif isinstance(message, dict):
            attrs = message.get("MessageAttributes")

        if not attrs:
            return headers

        sentry_trace = attrs.get(SENTRY_TRACE_ATTR)
        baggage = attrs.get(BAGGAGE_ATTR)

        if sentry_trace:
            value = _get_string_value(sentry_trace)
            if value:
                headers[SENTRY_TRACE_ATTR] = value
        if baggage:
            value = _get_string_value(baggage)
            if value:
                headers[BAGGAGE_ATTR] = value
    except Exception as e:
        logger.debug("Failed to extract Sentry trace from SQS message: %s", e)

    return headers
