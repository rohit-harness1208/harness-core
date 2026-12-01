"""
Specialized error capture for VAPI processors.
Wraps Sentry with processor-specific context tags.
"""

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from libs.sentry import capture_exception


def capture_processor_error(
    error: Exception,
    call_id: str,
    processor_name: str,
    error_type: str,
    message_id: Optional[str] = None,
    session_id: Optional[str] = None,
    additional_context: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Capture a processor error in Sentry with rich context.

    Args:
        error: The exception that occurred.
        call_id: Call identifier.
        processor_name: Name of the processor (e.g. "vapi_webhook", "vapi_eoc").
        error_type: Category of error (e.g. "json_decode", "s3_storage", "processing_error").
        message_id: SQS message identifier (optional).
        session_id: Session identifier (optional).
        additional_context: Extra key/value pairs to include (optional).

    Returns:
        Sentry event ID.
    """
    tags = {
        "error_type": "processor_error",
        "processor": processor_name,
        "processor_error_type": error_type,
        "call_id": call_id,
    }
    if message_id:
        tags["message_id"] = message_id
    if session_id:
        tags["session_id"] = session_id

    contexts = {
        "processor": {
            "name": processor_name,
            "call_id": call_id,
            "error_type": error_type,
            "message_id": message_id,
            "session_id": session_id,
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
