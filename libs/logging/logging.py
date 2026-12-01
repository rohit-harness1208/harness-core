import logging
import os
from contextvars import ContextVar
from typing import Optional

# Context variables for request tracking
session_id_var: ContextVar[str] = ContextVar("session_id", default="-")
user_id_var: ContextVar[str] = ContextVar("user_id", default="-")
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
auth_id_var: ContextVar[str] = ContextVar("auth_id", default="-")
app_id_var: ContextVar[str] = ContextVar("app_id", default="-")


def _get_trace_context() -> tuple[str, str]:
    """Return the active Sentry (trace_id, span_id), or ("-", "-") if none.

    Embedding these in every log line lets us pivot from a log to its full
    distributed trace in Sentry (and any log aggregator). Imported lazily and
    defensively so logging never fails if Sentry is uninitialized.
    """
    try:
        import sentry_sdk

        span = sentry_sdk.get_current_span()
        if span is not None:
            return span.trace_id or "-", span.span_id or "-"
    except Exception:
        pass
    return "-", "-"


class SessionContextFilter(logging.Filter):
    """Filter that adds session and trace context to log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.session_id = session_id_var.get()
        record.user_id = user_id_var.get()
        record.request_id = request_id_var.get()
        record.auth_id = auth_id_var.get()
        record.app_id = app_id_var.get()
        record.trace_id, record.span_id = _get_trace_context()
        return True


def setup_logging():
    """
    Configure centralized logging for the entire application.
    This should be called once at application startup.
    """
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()

    # Remove any existing handlers to avoid duplicates
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s [%(request_id)s|%(user_id)s|%(auth_id)s|%(app_id)s] "
        "[trace=%(trace_id)s span=%(span_id)s] %(name)s: %(message)s"
    )

    # Create handler with context filter
    handler = logging.StreamHandler()
    handler.addFilter(SessionContextFilter())
    handler.setFormatter(formatter)

    # Configure root logger
    root_logger.setLevel(getattr(logging, log_level, logging.INFO))
    root_logger.addHandler(handler)

    # Local-dev-only: also persist logs to a file, same formatter/filter as
    # the stream handler above (additive, not a parallel logging system).
    # Never set ENABLE_FILE_LOGGING in a deployed environment's config.
    if os.getenv("ENABLE_FILE_LOGGING", "").lower() == "true":
        file_handler = logging.FileHandler(os.getenv("BE_LOG_FILE_PATH", "be.log"))
        file_handler.addFilter(SessionContextFilter())
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    # Disable uvicorn access logs
    logging.getLogger("uvicorn.access").disabled = True


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for the given module name.

    Args:
        name: The module name (typically __name__)

    Returns:
        Logger instance configured with the application settings
    """
    return logging.getLogger(name)


def set_session_context(
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    request_id: Optional[str] = None,
    auth_id: Optional[str] = None,
    app_id: Optional[str] = None,
):
    """
    Set the session context for logging. Returns tokens for cleanup.

    Args:
        session_id: Session ID to include in logs
        user_id: User ID to include in logs
        request_id: Request ID to include in logs

    Returns:
        Tuple of context tokens for cleanup with reset_session_context()
    """
    tokens = []

    if session_id is not None:
        tokens.append(("session_id", session_id_var.set(session_id)))
    if user_id is not None:
        tokens.append(("user_id", user_id_var.set(user_id)))
    if request_id is not None:
        tokens.append(("request_id", request_id_var.set(request_id)))
    if auth_id is not None:
        tokens.append(("auth_id", auth_id_var.set(auth_id)))
    if app_id is not None:
        tokens.append(("app_id", app_id_var.set(app_id)))

    return tokens


def reset_session_context(tokens):
    """
    Reset the session context using the tokens from set_session_context.

    Args:
        tokens: Tokens returned from set_session_context()
    """
    for var_name, token in tokens:
        if var_name == "session_id":
            session_id_var.reset(token)
        elif var_name == "user_id":
            user_id_var.reset(token)
        elif var_name == "request_id":
            request_id_var.reset(token)
        elif var_name == "app_id":
            app_id_var.reset(token)
        elif var_name == "auth_id":
            auth_id_var.reset(token)


class SessionContextManager:
    """Context manager for session logging context."""

    def __init__(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        request_id: Optional[str] = None,
        auth_id: Optional[str] = None,
        app_id: Optional[str] = None,
    ):
        self.session_id = session_id
        self.user_id = user_id
        self.request_id = request_id
        self.auth_id = auth_id
        self.app_id = app_id
        self.tokens = None

    def __enter__(self):
        self.tokens = set_session_context(
            self.session_id, self.user_id, self.request_id, self.auth_id, self.app_id
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.tokens:
            reset_session_context(self.tokens)
