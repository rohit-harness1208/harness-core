"""Text embeddings: which deployment an embeddings request goes to.

Vendor-neutral entry point for features and client packs:
``LlmGateway.embed(model, text)``. The deployment is chosen from settings for
the whole process, not per client vendor, exactly as the old call site chose
it:

- ``OPENAI_EMBEDDINGS_URL`` + ``OPENAI_EMBEDDINGS_KEY`` both set: the Azure
  deployment that URL names (``AzureOpenAiLlmConnector.embeddings_client``);
- else ``OPENAI_API_KEY`` set: public OpenAI with ``model``;
- else ``LlmNotConfigured`` (a ``RuntimeError``, the old error type) with the
  old message.

Copied from the old IVIS document-search tool's ``get_ivis_data.py`` (see the
comment below for its path): ``_get_embeddings_client_and_model`` and the
``embeddings.create`` call in ``_generate_query_embedding``. Changes: the variables are read from settings
(raw fields, so blank / placeholder values behave as the old
``os.environ.get(NAME, "")`` reads did); the Azure URL parsing lives on the
Azure plug; the missing-credentials error is ``LlmNotConfigured`` (a
``RuntimeError`` subclass) with the same message.
"""

from __future__ import annotations

import asyncio
from typing import Any

from control_plane.config import Settings
from control_plane.connectors.llm.azure_openai import AzureOpenAiLlmConnector
from control_plane.connectors.llm.base import LlmNotConfigured
from control_plane.connectors.llm.openai import OpenAiLlmConnector

# Old call site: libs/tenant_configs/<client>/workflow_tools/tools/get_ivis_data.py
# (the J&J pack's IVIS tool).
NO_CREDENTIALS = (
    "No embeddings credentials: set OPENAI_EMBEDDINGS_URL + OPENAI_EMBEDDINGS_KEY "
    "or OPENAI_API_KEY"
)


def embeddings_client(settings: Settings, model: str) -> tuple[Any, str]:
    """``(sync SDK client, model or deployment name)`` for ``model``."""
    llm = settings.llm
    url = llm.embeddings_url or ""
    key = llm.embeddings_api_key.get_secret_value() if llm.embeddings_api_key else ""
    if url and key:
        return AzureOpenAiLlmConnector.embeddings_client(url, key, model)
    # The old check was ``os.environ.get("OPENAI_API_KEY")`` (raw), and the
    # client was ``OpenAI()``, which reads the key from the environment itself.
    if settings.orchestration.openai_api_key:
        return OpenAiLlmConnector().client(), model
    raise LlmNotConfigured(NO_CREDENTIALS)


def embed(settings: Settings, model: str, text: str) -> list[float]:
    """The embedding of ``text`` (one input, the first vector returned)."""
    client, name = embeddings_client(settings, model)
    response = client.embeddings.create(model=name, input=text)
    return response.data[0].embedding


async def aembed_many(
    settings: Settings, model: str, texts: list[str], batch: int = 256
) -> tuple[list[list[float]], int]:
    """Embeddings of many texts (one request per ``batch``) and the input
    tokens the provider counted. The same deployment choice as ``embed`` (never
    the big-model path); the blocking client runs off the event loop."""
    client, name = embeddings_client(settings, model)

    def one(chunk: list[str]) -> tuple[list[list[float]], int]:
        response = client.embeddings.create(model=name, input=chunk)
        usage = getattr(response, "usage", None)
        return (
            [d.embedding for d in sorted(response.data, key=lambda d: d.index)],
            int(getattr(usage, "prompt_tokens", 0) or 0),
        )

    vectors: list[list[float]] = []
    tokens = 0
    for start in range(0, len(texts), batch):
        got, used = await asyncio.to_thread(one, texts[start : start + batch])
        vectors.extend(got)
        tokens += used
    return vectors, tokens
