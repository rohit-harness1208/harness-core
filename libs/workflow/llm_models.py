"""Single switchboard for the text LLM every feature uses (CLIENTA-147).

``llm_models.json`` (next to this file) maps a use case to the model and the
client params it is called with, plus an optional ``fallback``::

    "compliance_judge": {
      "model": "gpt-5.6-terra", "params": {"reasoning_effort": "low"},
      "fallback": {"model": "gpt-5.2", "params": {"temperature": 0.3}}
    }

To move a feature to another model, edit its entry there — every call site reads
it through ``get_llm_config``, so no code change is needed. On Azure ``model`` is
the *deployment* name, so the ClientA gateway must expose a deployment called exactly
that.

A tenant can carry its own ``libs/tenant_configs/<tenant>/llm_models.json``; for
``get_llm_config(use_case, tenant)`` an entry there wins over the shared one.
Tenant-only features keep their entries in their tenant file.

``fallback`` keeps a model switch from being a breaking change: when the primary
call is rejected outright — 404 (deployment missing on the gateway) or 400
(param/model unsupported) — the same request is retried once on the fallback,
which is the exact pre-switch setup. Every fallback is logged as a warning, so a
misconfigured deployment shows up in the logs instead of hiding behind the retry.

``params`` use the Chat Completions / LangChain spelling (``reasoning_effort``,
``max_tokens``, ``temperature``); Responses-API callers translate them with
``LLMConfig.responses_params()``. They must suit the model: every GPT-5.6 and
GPT-6 model 400s on a non-default ``temperature`` (measured on the OpenAI API
2026-10-13), and GPT-6.1 Sol / GPT-6 Astra also reject ``reasoning_effort:
none`` — ``_parse`` refuses the temperature case up front. ``max_tokens`` is only
valid on LangChain-built and Responses-API clients; raw Chat Completions callers
must not set it.

Keys starting with ``_`` are documentation and are skipped by the loader. The
``_notes`` entry in each file records what is deliberately NOT configured here,
and where it lives: voice/realtime/transcription models, embedding models
(changing one invalidates every stored vector until the index is rebuilt, so it
is a migration, not a config edit) and a legacy, unused tool copy.
"""

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Awaitable, Callable, Dict, Optional, TypeVar

import openai
from langchain_core.callbacks import BaseCallbackHandler

from libs.logging.logging import get_logger

logger = get_logger(__name__)

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "llm_models.json")
_TENANT_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "tenant_configs"
)

# Errors meaning "this model/params can't serve the request at all", as opposed
# to transient failures (rate limits, timeouts), which the clients retry.
FALLBACK_ERRORS = (openai.NotFoundError, openai.BadRequestError)

T = TypeVar("T")


@dataclass(frozen=True)
class LLMConfig:
    model: str
    params: Dict[str, Any] = field(default_factory=dict)
    fallback: Optional["LLMConfig"] = None

    def params_for(self, model: str) -> Dict[str, Any]:
        """``params`` when calling the configured model, else ``{}``.

        For callers whose credentials-missing fallback swaps in a different
        model (e.g. ``gpt-4.1``), which may reject these params.
        """
        return dict(self.params) if model == self.model else {}

    def responses_params(self) -> Dict[str, Any]:
        """``params`` translated for the Responses API (``client.responses.*``)."""
        return responses_kwargs(self.params)


def responses_kwargs(params: Dict[str, Any]) -> Dict[str, Any]:
    """Translate Chat-Completions-spelled ``params`` for the Responses API."""
    out = dict(params)
    if "reasoning_effort" in out:
        out["reasoning"] = {"effort": out.pop("reasoning_effort")}
    if "max_tokens" in out:
        out["max_output_tokens"] = out.pop("max_tokens")
    return out


def rejects_temperature(model: str) -> bool:
    """True for GPT-5.6 / GPT-6, which 400 on a non-default temperature."""
    return model.startswith(("gpt-5.6", "gpt-6"))


def _parse(use_case: str, entry: dict) -> LLMConfig:
    cfg = LLMConfig(model=entry["model"], params=entry.get("params", {}))
    if rejects_temperature(cfg.model) and "temperature" in cfg.params:
        raise ValueError(
            f"llm_models.json: {use_case!r} sets temperature, which "
            f"{cfg.model} rejects — use reasoning_effort instead"
        )
    return cfg


def _load_file(path: str) -> Dict[str, LLMConfig]:
    with open(path) as f:
        raw = json.load(f)
    configs = {}
    for use_case, entry in raw.items():
        if use_case.startswith("_"):  # documentation (e.g. "_notes"), not a use case
            continue
        cfg = _parse(use_case, entry)
        if entry.get("fallback"):
            fallback = _parse(f"{use_case}.fallback", entry["fallback"])
            cfg = LLMConfig(cfg.model, cfg.params, fallback)
        configs[use_case] = cfg
    return configs


@lru_cache(maxsize=None)
def _load() -> Dict[str, LLMConfig]:
    return _load_file(_CONFIG_PATH)


@lru_cache(maxsize=None)
def _load_tenant(tenant: str) -> Dict[str, LLMConfig]:
    path = os.path.join(_TENANT_CONFIG_DIR, tenant.strip().lower(), "llm_models.json")
    return _load_file(path) if os.path.exists(path) else {}


def _copy(cfg: Optional[LLMConfig]) -> Optional[LLMConfig]:
    if cfg is None:
        return None
    return LLMConfig(cfg.model, dict(cfg.params), _copy(cfg.fallback))


def get_llm_config(use_case: str, tenant: Optional[str] = None) -> LLMConfig:
    """The configured model + params for ``use_case``.

    Looks in ``tenant``'s own llm_models.json first (when given), then in the
    shared one. Returns a copy — the loaded config is cached and shared.
    """
    if tenant:
        tenant_configs = _load_tenant(tenant)
        if use_case in tenant_configs:
            return _copy(tenant_configs[use_case])
    return _copy(_load()[use_case])


def _log_fallback(cfg: LLMConfig, exc: Exception) -> None:
    logger.warning(
        "[llm_models] %s rejected the request (%s: %s) — retrying on fallback %s",
        cfg.model,
        type(exc).__name__,
        str(exc)[:200],
        cfg.fallback.model,
    )


def call_with_fallback(
    cfg: LLMConfig, model: str, call: Callable[[str, Dict[str, Any]], T]
) -> T:
    """Run ``call(model, params)``; on a ``FALLBACK_ERRORS`` rejection of the
    configured model, retry once as ``call(fallback.model, fallback.params)``.

    ``model`` is what the caller's client resolved to — when that is not the
    configured model (a credentials-missing fallback such as ``gpt-4.1``), no
    params are sent and nothing is retried.
    """
    try:
        return call(model, cfg.params_for(model))
    except FALLBACK_ERRORS as exc:
        if cfg.fallback is None or model != cfg.model:
            raise
        _log_fallback(cfg, exc)
        return call(cfg.fallback.model, dict(cfg.fallback.params))


async def acall_with_fallback(
    cfg: LLMConfig, model: str, call: Callable[[str, Dict[str, Any]], Awaitable[T]]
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

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        logger.warning(
            "[llm_models] %s rejected the request — retrying on fallback %s",
            self.cfg.model,
            self.cfg.fallback.model,
        )


def chat_model(cfg: LLMConfig, build: Callable[..., Any]):
    """A LangChain chat model for ``cfg``: ``build(model, **params)``, falling
    back to ``build(fallback.model, **fallback.params)`` on ``FALLBACK_ERRORS``.

    ``.with_structured_output()`` / ``.ainvoke()`` work as on a plain model —
    ``RunnableWithFallbacks`` applies them to both models.
    """
    primary = build(cfg.model, **cfg.params)
    if cfg.fallback is None:
        return primary
    fallback = build(
        cfg.fallback.model, callbacks=[_FallbackLogger(cfg)], **cfg.fallback.params
    )
    return primary.with_fallbacks([fallback], exceptions_to_handle=FALLBACK_ERRORS)
