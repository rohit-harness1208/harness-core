"""
Sentry configuration module for initializing and configuring Sentry SDK.
"""

import logging
import os

import sentry_sdk
from sentry_sdk.integrations.asyncio import AsyncioIntegration
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.logging import LoggingIntegration

from libs.logging.logging import get_logger

logger = get_logger(__name__)


def _build_integrations() -> list:
    """Build the list of Sentry integrations.

    Core integrations (FastAPI, asyncio, logging) are always enabled. The
    remaining integrations are auto-enabled by the SDK when their library is
    detected, but we register them explicitly so the configuration is
    self-documenting and tunable. Each optional integration is added
    defensively so that a missing library or SDK version mismatch degrades
    gracefully instead of breaking Sentry initialization entirely.
    """
    integrations = [
        FastApiIntegration(),
        AsyncioIntegration(),
        LoggingIntegration(
            level=None,  # Don't attach logs as breadcrumbs
            event_level=logging.ERROR,  # Send error-level logs as events
        ),
    ]

    # Data-layer + infra integrations create spans for DB, cache, AWS, and
    # outbound HTTP operations. These nest under the active transaction.
    _add_integration(integrations, "sentry_sdk.integrations.boto3", "Boto3Integration")
    _add_integration(
        integrations, "sentry_sdk.integrations.sqlalchemy", "SqlalchemyIntegration"
    )
    _add_integration(
        integrations, "sentry_sdk.integrations.asyncpg", "AsyncPGIntegration"
    )
    _add_integration(integrations, "sentry_sdk.integrations.redis", "RedisIntegration")
    _add_integration(integrations, "sentry_sdk.integrations.httpx", "HttpxIntegration")
    _add_integration(
        integrations, "sentry_sdk.integrations.aiohttp", "AioHttpIntegration"
    )
    _add_integration(
        integrations, "sentry_sdk.integrations.starlette", "StarletteIntegration"
    )

    # AI integrations feed Sentry's AI Agents dashboard. include_prompts is
    # forced off so LLM inputs/outputs (potential PHI) are never sent, even
    # though send_default_pii is True for request/user context.
    _add_integration(
        integrations,
        "sentry_sdk.integrations.langchain",
        "LangchainIntegration",
        include_prompts=False,
    )
    _add_integration(
        integrations,
        "sentry_sdk.integrations.langgraph",
        "LanggraphIntegration",
        include_prompts=False,
    )
    _add_integration(
        integrations,
        "sentry_sdk.integrations.openai",
        "OpenAIIntegration",
        include_prompts=False,
    )

    return integrations


def _add_integration(
    integrations: list, module_path: str, class_name: str, **kwargs
) -> None:
    """Import and instantiate an optional Sentry integration defensively.

    If the integration module/class is unavailable (library not installed or
    SDK version mismatch) or rejects the provided kwargs, we fall back to a
    no-arg instantiation and finally skip it, logging at debug level.
    """
    try:
        module = __import__(module_path, fromlist=[class_name])
        integration_cls = getattr(module, class_name)
    except Exception as e:
        logger.debug("Sentry integration %s not available: %s", class_name, e)
        return

    try:
        integrations.append(integration_cls(**kwargs))
    except TypeError:
        # Older/newer SDK may not accept the kwargs (e.g. include_prompts).
        try:
            integrations.append(integration_cls())
        except Exception as e:
            logger.debug("Failed to initialize %s: %s", class_name, e)
    except Exception as e:
        logger.debug("Failed to initialize %s: %s", class_name, e)


def setup_sentry() -> None:
    """
    Initialize and configure Sentry SDK for error tracking.

    Environment Variables:
        SENTRY_DSN: Sentry Data Source Name (required)
        SENTRY_ENVIRONMENT: Environment name (dev, staging, prod)
        SENTRY_RELEASE: Application release version
        SENTRY_TRACES_SAMPLE_RATE: Performance monitoring sample rate (0.0-1.0)
        SENTRY_PROFILES_SAMPLE_RATE: Profiling sample rate (0.0-1.0)
    """
    sentry_dsn = os.getenv("SENTRY_DSN")

    if not sentry_dsn:
        logger.warning("SENTRY_DSN not configured, Sentry will not be initialized")
        return

    environment = os.getenv("SENTRY_ENVIRONMENT", os.getenv("ENVIRONMENT", "dev"))
    release = os.getenv("SENTRY_RELEASE", "unknown")
    traces_sample_rate = float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "1"))
    profiles_sample_rate = float(os.getenv("SENTRY_PROFILES_SAMPLE_RATE", "1"))

    # Configure integrations (core + auto-enabling data/infra/AI integrations)
    integrations = _build_integrations()

    # Build init kwargs so optional settings can be added conditionally.
    init_kwargs = dict(
        dsn=sentry_dsn,
        environment=environment,
        release=release,
        traces_sample_rate=traces_sample_rate,
        profiles_sample_rate=profiles_sample_rate,
        integrations=integrations,
        # Performance monitoring
        enable_tracing=True,
        # Attach stacktrace to messages
        attach_stacktrace=True,
        # Send default PII (Personally Identifiable Information). Note: LLM
        # prompts/outputs are still excluded via include_prompts=False on the
        # AI integrations to avoid sending PHI.
        send_default_pii=True,
        # Debug mode - disabled to reduce verbose logs
        debug=False,
        # Before send hook to filter sensitive data
        before_send=_before_send_hook,
        # Before send transaction hook
        before_send_transaction=_before_send_transaction_hook,
    )

    # Control which outbound requests get sentry-trace / baggage headers
    # attached for distributed tracing. Comma-separated regexes/substrings via
    # env; when unset, the SDK default (propagate to all outgoing requests) is
    # used so frontend->backend->internal-service traces stay linked.
    trace_propagation_targets = os.getenv("SENTRY_TRACE_PROPAGATION_TARGETS")
    if trace_propagation_targets:
        init_kwargs["trace_propagation_targets"] = [
            target.strip()
            for target in trace_propagation_targets.split(",")
            if target.strip()
        ]

    # Initialize Sentry
    sentry_sdk.init(**init_kwargs)

    # Set global context
    sentry_sdk.set_context(
        "application",
        {
            "name": "acme Harness Backend",
            "version": "2.0.0",
            "environment": environment,
        },
    )

    # Tag every event with the tenant this process serves (each tenant is
    # deployed as its own set of services, so this is process-wide, not
    # per-request).
    tenant_name = os.getenv("TENANT_NAME")
    if tenant_name:
        sentry_sdk.set_tag("tenant", tenant_name)

    logger.info(f"Sentry initialized successfully for environment: {environment}")


def _before_send_hook(event, hint):
    """
    Filter and modify events before sending to Sentry.
    Use this to remove sensitive information or filter out unwanted errors.
    """
    _redact_event_headers(event)

    # Filter out health check 404s
    if "request" in event and "url" in event["request"]:
        url = event["request"]["url"]
        if any(path in url.lower() for path in ["/health", "/favicon.ico"]):
            return None

    return event


def _redact_event_headers(event) -> None:
    """Redact sensitive request headers (``libs.security.sensitive_headers``)
    — case-insensitively — wherever an event carries them: the integration's
    ``request`` and the ``request`` context ``SentryMiddleware`` sets."""
    from libs.security.sensitive_headers import redact_headers

    for holder in (event.get("request"), (event.get("contexts") or {}).get("request")):
        if isinstance(holder, dict) and isinstance(holder.get("headers"), dict):
            holder["headers"] = redact_headers(holder["headers"])


def _before_send_transaction_hook(event, hint):
    """
    Filter and modify transaction events before sending to Sentry.
    """
    _redact_event_headers(event)
    # Don't send health check transactions
    if event.get("transaction"):
        transaction_name = event["transaction"]
        if any(
            path in transaction_name.lower() for path in ["/health", "/favicon.ico"]
        ):
            return None

    return event


def is_sentry_enabled() -> bool:
    """Check if Sentry is enabled and configured."""
    return bool(os.getenv("SENTRY_DSN"))
