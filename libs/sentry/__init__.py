"""
Sentry integration library for error tracking and monitoring.

This module provides:
- Sentry configuration and initialization
- Error capture utilities
- FastAPI middleware integration
- Custom context and tags management
"""

from .capture import (
    add_breadcrumb,
    capture_exception,
    capture_message,
    capture_processor_error,
    set_context,
    set_tag,
    set_user,
)
from .config import setup_sentry
from .crons import cron_monitor
from .middleware import SentryMiddleware
from .trace_propagation import (
    extract_sentry_trace_from_sqs_message,
    inject_sentry_trace_into_sqs_attributes,
)

__all__ = [
    "setup_sentry",
    "capture_exception",
    "capture_message",
    "capture_processor_error",
    "add_breadcrumb",
    "set_context",
    "set_tag",
    "set_user",
    "SentryMiddleware",
    "cron_monitor",
    "extract_sentry_trace_from_sqs_message",
    "inject_sentry_trace_into_sqs_attributes",
]
