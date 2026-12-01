"""Which model each use case calls, and the one-step fallback.

``models.json`` (next to this file) maps a use case to the model and the
client params it is called with, plus an optional ``fallback``::

    "compliance_judge": {
      "model": "gpt-5.6-terra", "params": {"reasoning_effort": "low"},
      "fallback": {"model": "gpt-5.2", "params": {"temperature": 0.3}}
    }

To move a use case to another model, edit its entry; no code change. On Azure
``model`` is the deployment name, so the gateway must expose a deployment
called exactly that.

A client can carry its own ``clients/<x>/llm_models.json``. Tenancy loads it
into the client's config and the gateway passes it here as ``overrides``; an
entry there replaces the shared entry whole (model, params and fallback).

``fallback`` keeps a model switch from being a breaking change: when the
primary call is rejected outright (404 missing deployment, 400 unsupported
param or model) the same request is retried once on the fallback, with a
warning in the logs.

``params`` use the Chat Completions / LangChain spelling (``reasoning_effort``,
``max_tokens``, ``temperature``); Responses-API callers translate them with
``LlmConfig.responses_params()``. GPT-5.6 and GPT-6 models reject a
non-default ``temperature``; ``parse_entry`` refuses that up front.

Keys starting with ``_`` are documentation and are skipped. Voice, realtime,
transcription and embedding models are deliberately not configured here.

Copied from ``libs/workflow/llm_models.py``; same behaviour, except that the
client file is passed in instead of read from ``libs/tenant_configs``.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

from langchain_core.callbacks import BaseCallbackHandler
from libs.logging.logging import get_logger

import openai
from control_plane.connectors.llm.capabilities import capabilities_for

logger = get_logger(__name__)

MODELS_FILE = Path(__file__).with_name("models.json")

# Errors meaning "this model/params can't serve the request at all", as opposed
# to transient failures (rate limits, timeouts), which the clients retry.
FALLBACK_ERRORS = (openai.NotFoundError, openai.BadRequestError)

T = TypeVar("T")


@dataclass(frozen=True)
class LlmConfig:
    """The model a use case calls, its params, and an optional fallback."""

    model: str
    params: dict[str, Any] = field(default_factory=dict)
    fallback: LlmConfig | None = None

    def params_for(self, model: str) -> dict[str, Any]:
        """``params`` when calling the configured model, else ``{}``.

        For a route whose credentials-missing fallback swaps in a different
        model (e.g. ``gpt-4.1``), which may reject these params.
        """
        return dict(self.params) if model == self.model else {}

    def responses_params(self) -> dict[str, Any]:
        """``params`` translated for the Responses API (``client.responses.*``)."""
        return responses_kwargs(self.params)

    def copy(self) -> LlmConfig:
        """A deep copy, so callers cannot change a cached config."""
        return LlmConfig(
            self.model,
            dict(self.params),
            self.fallback.copy() if self.fallback else None,
        )


def responses_kwargs(params: Mapping[str, Any]) -> dict[str, Any]:
    """Translate Chat-Completions-spelled ``params`` for the Responses API."""
    out = dict(params)
    if "reasoning_effort" in out:
        out["reasoning"] = {"effort": out.pop("reasoning_effort")}
    if "max_tokens" in out:
        out["max_output_tokens"] = out.pop("max_tokens")
    return out


def rejects_temperature(model: str) -> bool:
    """True for GPT-5.6 / GPT-6, which 400 on a non-default temperature."""
    caps = capabilities_for(model)
    if caps is not None:
        return not caps.temperature
    return model.startswith(("gpt-5.6", "gpt-6"))


def _parse(use_case: str, entry: Mapping[str, Any]) -> LlmConfig:
    cfg = LlmConfig(model=entry["model"], params=dict(entry.get("params", {})))
    if rejects_temperature(cfg.model) and "temperature" in cfg.params:
        raise ValueError(
            f"llm_models.json: {use_case!r} sets temperature, which "
            f"{cfg.model} rejects — use reasoning_effort instead"
        )
    return cfg


def parse_models(raw: Mapping[str, Any]) -> dict[str, LlmConfig]:
    """Parse a models file's content; ``_``-prefixed keys are skipped."""
    configs = {}
    for use_case, entry in raw.items():
        if use_case.startswith("_"):  # documentation (e.g. "_notes"), not a use case
            continue
        cfg = _parse(use_case, entry)
        if entry.get("fallback"):
            fallback = _parse(f"{use_case}.fallback", entry["fallback"])
            cfg = LlmConfig(cfg.model, cfg.params, fallback)
        configs[use_case] = cfg
    return configs


def load_models_file(path: Path) -> dict[str, LlmConfig]:
    """Read and parse a models file."""
    return parse_models(json.loads(path.read_text(encoding="utf-8")))


@lru_cache(maxsize=None)
def shared_models() -> Mapping[str, LlmConfig]:
    """The shared ``models.json``, loaded once."""
    return load_models_file(MODELS_FILE)


def get_llm_config(
    use_case: str, overrides: Mapping[str, LlmConfig] | None = None
) -> LlmConfig:
    """The configured model + params for ``use_case``.

    Looks in the client's ``overrides`` first (when given), then in the shared
    file. Returns a copy; the loaded config is cached and shared. An unknown
    use case raises ``KeyError``.
    """
    if overrides and use_case in overrides:
        return overrides[use_case].copy()
    return shared_models()[use_case].copy()


def _log_fallback(cfg: LlmConfig, exc: Exception) -> None:
    logger.warning(
        "[llm_models] %s rejected the request (%s: %s) — retrying on fallback %s",
        cfg.model,
        type(exc).__name__,
        str(exc)[:200],
        cfg.fallback.model,
    )


def call_with_fallback(
    cfg: LlmConfig, model: str, call: Callable[[str, dict[str, Any]], T]
) -> T:
    """Run ``call(model, params)``; on a ``FALLBACK_ERRORS`` rejection of the
    configured model, retry once as ``call(fallback.model, fallback.params)``.

    ``model`` is what the route resolved to. When that is not the configured
    model (a credentials-missing fallback such as ``gpt-4.1``), no params are
    sent and nothing is retried.
    """
    try:
        return call(model, cfg.params_for(model))
    except FALLBACK_ERRORS as exc:
        if cfg.fallback is None or model != cfg.model:
            raise
        _log_fallback(cfg, exc)
        return call(cfg.fallback.model, dict(cfg.fallback.params))


async def acall_with_fallback(
    cfg: LlmConfig, model: str, call: Callable[[str, dict[str, Any]], Awaitable[T]]
) -> T:
    """Async ``call_with_fallback``."""
    try:
        return await call(model, cfg.params_for(model))
    except FALLBACK_ERRORS as exc:
        if cfg.fallback is None or model != cfg.model:
            raise
        _log_fallback(cfg, exc)
        return await call(cfg.fallback.model, dict(cfg.fallback.params))


class _FallbackLogger(BaseCallbackHandler):
    """Attached to a LangChain fallback model; it only starts when the primary
    was rejected, so its start is exactly the moment to warn."""

    def __init__(self, cfg: LlmConfig):
        self.cfg = cfg

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        logger.warning(
            "[llm_models] %s rejected the request — retrying on fallback %s",
            self.cfg.model,
            self.cfg.fallback.model,
        )


def chat_model(cfg: LlmConfig, build: Callable[..., Any]) -> Any:
    """A LangChain chat model for ``cfg``: ``build(model, **params)``, falling
    back to ``build(fallback.model, **fallback.params)`` on ``FALLBACK_ERRORS``.

    ``.with_structured_output()`` / ``.ainvoke()`` work as on a plain model;
    ``RunnableWithFallbacks`` applies them to both models.
    """
    primary = build(cfg.model, **cfg.params)
    if cfg.fallback is None:
        return primary
    fallback = build(
        cfg.fallback.model, callbacks=[_FallbackLogger(cfg)], **cfg.fallback.params
    )
    return primary.with_fallbacks([fallback], exceptions_to_handle=FALLBACK_ERRORS)
