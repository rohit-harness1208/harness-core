"""
Langfuse tracing plugin for LLM observability.

Designed to behave like the Sentry plugin (``libs/sentry/config.py``):

  - Only active when ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY`` are
    set. When keys are absent every helper is a silent no-op so code runs
    untraced (e.g. local dev without keys).
  - Fire-and-forget: a Langfuse failure must never break a main path. Every
    public helper is wrapped defensively and degrades to running untraced.
  - PHI-safe: prompt/completion content is masked at export via
    ``mask_otel_spans`` so LLM inputs/outputs never leave the process, matching
    Sentry's ``include_prompts=False`` stance. Only timings, token counts,
    tool/span names, and trace structure are sent.
  - Cross-linked with Sentry: the current Sentry trace id (a 32-hex string,
    which is also a valid Langfuse trace id) is reused as the Langfuse root
    trace id, and a ``langfuse_trace_url`` tag is set on the Sentry scope so
    each system links to the other.
"""

import os
from typing import Any, Optional

from libs.logging.logging import get_logger

logger = get_logger(__name__)

# Reserved metadata keys the Langfuse LangChain CallbackHandler reads off the
# RunnableConfig to populate trace attributes.
_LF_SESSION_ID = "langfuse_session_id"
_LF_USER_ID = "langfuse_user_id"
_LF_TAGS = "langfuse_tags"
_LF_TRACE_ID = "langfuse_trace_id"

# OpenTelemetry attribute keys that carry raw prompt/completion content. These
# are dropped at export so PHI never reaches Langfuse. Matched as prefixes
# because indexed variants exist (gen_ai.prompt.0.content, ...).
_CONTENT_ATTR_PREFIXES = (
    "gen_ai.prompt",
    "gen_ai.completion",
    "gen_ai.request.messages",
    "gen_ai.response.messages",
    "langfuse.observation.input",
    "langfuse.observation.output",
    "langfuse.trace.input",
    "langfuse.trace.output",
    "input.value",
    "output.value",
)


# Sentinel the CDK/ECS task definitions use for unset optional env vars.
_UNSET_SENTINEL = "not-provided"


def _env(name: str) -> Optional[str]:
    """Read an env var, treating blanks and the infra ``not-provided`` sentinel
    as unset."""
    value = os.getenv(name)
    if not value or value == _UNSET_SENTINEL:
        return None
    return value


def is_langfuse_enabled() -> bool:
    """Return True only when Langfuse keys are configured (mirrors
    ``is_sentry_enabled``)."""
    return bool(_env("LANGFUSE_PUBLIC_KEY") and _env("LANGFUSE_SECRET_KEY"))


def _langfuse_host() -> Optional[str]:
    """Resolve the Langfuse host, tolerating the repo's ``LANGFUSE_BASE_URL``
    in addition to the SDK-standard ``LANGFUSE_HOST``."""
    return _env("LANGFUSE_HOST") or _env("LANGFUSE_BASE_URL")


def _mask_llm_io(*, params: Any) -> Any:
    """Export-stage masking hook.

    Drops raw prompt/completion content attributes from every span this client
    exports — both Langfuse SDK spans (LangChain CallbackHandler) and
    third-party OpenTelemetry spans (the ``langfuse.openai`` wrapper) — while
    leaving usage, timings, and structure intact. Runs on the exporter worker
    thread; kept fast and defensive so it can never break the export queue.
    """
    try:
        from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

        patches = {}
        for identifier, span in params.spans.items():
            try:
                attributes = getattr(span, "attributes", {}) or {}
                to_delete = tuple(
                    key for key in attributes if key.startswith(_CONTENT_ATTR_PREFIXES)
                )
                if to_delete:
                    patches[identifier] = OtelSpanPatch(
                        delete_attributes=to_delete,
                        set_attributes={"masking.applied": True},
                    )
            except Exception:
                # Never let a single malformed span abort masking of the batch.
                continue

        return MaskOtelSpansResult(span_patches=patches)
    except Exception as e:
        logger.debug("Langfuse masking hook failed, leaving batch unchanged: %s", e)
        return None


_setup_done = False


def setup_langfuse() -> None:
    """Initialise the global Langfuse client once, with content masking.

    No-op (and a debug log) when keys are absent, so it is safe to call
    unconditionally at startup in every entrypoint.
    """
    global _setup_done
    if _setup_done:
        return
    if not is_langfuse_enabled():
        logger.debug("LANGFUSE keys not configured, Langfuse will not be initialised")
        return

    try:
        from langfuse import Langfuse

        client_kwargs = dict(
            public_key=_env("LANGFUSE_PUBLIC_KEY"),
            secret_key=_env("LANGFUSE_SECRET_KEY"),
        )
        host = _langfuse_host()
        if host:
            client_kwargs["host"] = host

        # Prefer the export-stage hook (covers third-party OpenAI-wrapper spans
        # too). Fall back to the legacy ``mask`` on older SDKs.
        try:
            Langfuse(mask_otel_spans=_mask_llm_io, **client_kwargs)
        except TypeError:
            Langfuse(mask=_legacy_mask, **client_kwargs)

        _setup_done = True
        logger.info("Langfuse initialised successfully (content masking enabled)")
    except Exception as e:
        logger.warning("Failed to initialise Langfuse: %s", e)


def _legacy_mask(*, data: Any, **_: Any) -> Any:
    """Legacy ``mask`` hook for SDK versions without ``mask_otel_spans``.

    Only covers data set through Langfuse SDK APIs (the CallbackHandler), not
    the raw OpenAI wrapper. Redacts strings/dicts/lists wholesale.
    """
    try:
        if isinstance(data, dict):
            return {k: _legacy_mask(data=v) for k, v in data.items()}
        if isinstance(data, list):
            return [_legacy_mask(data=item) for item in data]
        if isinstance(data, str):
            return "[REDACTED]"
        return data
    except Exception:
        return "[REDACTED]"


def _current_sentry_trace_id() -> Optional[str]:
    """Return the active Sentry trace id (32-hex) or None.

    Used to reuse Sentry's trace id as the Langfuse root trace id so the two
    systems share a join key.
    """
    try:
        import sentry_sdk

        span = sentry_sdk.get_current_span()
        trace_id = getattr(span, "trace_id", None) if span else None
        if not trace_id:
            scope = sentry_sdk.get_current_scope()
            propagation_context = getattr(scope, "_propagation_context", None)
            trace_id = getattr(propagation_context, "trace_id", None)
        if trace_id and isinstance(trace_id, str) and len(trace_id) == 32:
            return trace_id
    except Exception as e:
        logger.debug("Could not read Sentry trace id: %s", e)
    return None


def _set_sentry_backlink(trace_id: str) -> None:
    """Set a ``langfuse_trace_url``/``langfuse_trace_id`` tag on the Sentry
    scope so a Sentry event links back to the Langfuse trace."""
    try:
        import sentry_sdk

        sentry_sdk.set_tag("langfuse_trace_id", trace_id)
        host = (_langfuse_host() or "").rstrip("/")
        if host:
            sentry_sdk.set_tag("langfuse_trace_url", f"{host}/trace/{trace_id}")
    except Exception as e:
        logger.debug("Could not set Sentry -> Langfuse backlink: %s", e)


def get_langfuse_callback():
    """Return a Langfuse LangChain ``CallbackHandler`` when enabled, else None.

    Defensive: any failure returns None so the caller runs untraced.
    """
    if not is_langfuse_enabled():
        return None
    try:
        from langfuse.langchain import CallbackHandler

        # Ensure the global client exists (idempotent).
        setup_langfuse()
        return CallbackHandler(public_key=_env("LANGFUSE_PUBLIC_KEY"))
    except Exception as e:
        logger.warning("Failed to build Langfuse callback: %s", e)
        return None


def apply_langfuse(
    config: Optional[dict] = None,
    *,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    run_id: Optional[str] = None,
    trace_name: Optional[str] = None,
    tags: Optional[list] = None,
    tenant_id: Optional[str] = None,
    extra_metadata: Optional[dict] = None,
) -> dict:
    """Return a NEW RunnableConfig with Langfuse tracing attached.

    Appends the Langfuse callback (never overwriting existing callbacks) and
    merges trace metadata (session/user/tags, plus the Sentry trace id reused
    as ``langfuse_trace_id`` and echoed as plain ``sentry_trace_id`` metadata).

    Fire-and-forget: on ANY error, or when Langfuse is disabled, the original
    ``config`` is returned unchanged so the main path is never affected.
    """
    base = dict(config) if config else {}
    if not is_langfuse_enabled():
        return base

    try:
        callback = get_langfuse_callback()
        if callback is None:
            return base

        new_config = dict(base)

        existing_callbacks = new_config.get("callbacks") or []
        if not isinstance(existing_callbacks, list):
            existing_callbacks = [existing_callbacks]
        new_config["callbacks"] = existing_callbacks + [callback]

        metadata = dict(new_config.get("metadata") or {})
        if session_id:
            metadata[_LF_SESSION_ID] = str(session_id)
        if user_id:
            metadata[_LF_USER_ID] = str(user_id)
        if tags:
            metadata[_LF_TAGS] = [t for t in tags if t]
        if tenant_id:
            metadata["tenant_id"] = str(tenant_id)
        if run_id:
            metadata["run_id"] = str(run_id)
        if trace_name:
            metadata["trace_name"] = str(trace_name)
        if extra_metadata:
            metadata.update(extra_metadata)

        sentry_trace_id = _current_sentry_trace_id()
        if sentry_trace_id:
            metadata[_LF_TRACE_ID] = sentry_trace_id
            metadata["sentry_trace_id"] = sentry_trace_id
            _set_sentry_backlink(sentry_trace_id)

        new_config["metadata"] = metadata

        if trace_name and "run_name" not in new_config:
            new_config["run_name"] = trace_name

        return new_config
    except Exception as e:
        logger.debug("apply_langfuse failed, running untraced: %s", e)
        return base


def flush_langfuse() -> None:
    """Best-effort flush of buffered traces, for short-lived jobs
    (processors/scheduler). Never raises."""
    if not is_langfuse_enabled():
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception as e:
        logger.debug("Langfuse flush failed: %s", e)
