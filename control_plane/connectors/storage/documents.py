"""Document management (Platform API): retrieval search and file links.

Auth is a product API key exchanged for a JWT, cached until its ``refresh_at``;
a 401 mid-session (e.g. the server's token store was evicted) forces one
refresh and a retry.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
import sentry_sdk
from libs.logging.logging import get_logger

from control_plane.config import SettingsError, get_settings

logger = get_logger(__name__)

_DEFAULT_TOP_K = 7
_REQUEST_TIMEOUT = 30.0


@dataclass(frozen=True)
class DocumentChunk:
    """One retrieval hit."""

    document_id: str
    document_name: str | None
    text: str
    page_number: int | None = None
    score: float | None = None
    is_internal: bool | None = None


class DocumentRetrieval:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        storage = get_settings().storage
        if api_key is None:
            if storage.doc_mgmt_product_key is None:
                raise SettingsError(
                    {"DOC_MGMT_PRODUCT_KEY": "required to call document management"}
                )
            api_key = storage.doc_mgmt_product_key.get_secret_value()
        self._api_key = api_key
        self._base_url = (base_url or storage.doc_mgmt_url).rstrip("/")
        self._token: str | None = None
        self._refresh_at: datetime | None = None
        self._lock = asyncio.Lock()
        self._http = http or httpx.AsyncClient(timeout=_REQUEST_TIMEOUT)

    def _token_fresh(self) -> bool:
        return bool(
            self._token and self._refresh_at and datetime.now(UTC) < self._refresh_at
        )

    async def _fetch_token(self) -> None:
        response = await self._http.post(
            f"{self._base_url}/api/auth/token", headers={"X-API-Key": self._api_key}
        )
        response.raise_for_status()
        data = response.json()["message"]
        self._token = data["token"]
        self._refresh_at = datetime.fromisoformat(data["refresh_at"])
        logger.info("doc_mgmt.token.issued refresh_at=%s", self._refresh_at)

    async def _ensure_token(self, force: bool = False) -> str:
        if not force and self._token_fresh():
            return self._token
        async with self._lock:
            if force or not self._token_fresh():
                await self._fetch_token()
        return self._token

    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Authenticated request; refreshes the token once on a 401."""
        url = f"{self._base_url}{path}"
        token = await self._ensure_token()
        response = await self._http.request(
            method, url, headers={"Authorization": f"Bearer {token}"}, **kwargs
        )
        if response.status_code == 401:
            logger.warning("doc_mgmt.token.expired forcing refresh")
            token = await self._ensure_token(force=True)
            response = await self._http.request(
                method, url, headers={"Authorization": f"Bearer {token}"}, **kwargs
            )
        return response

    async def query(
        self,
        query: str,
        persona: str | None = None,
        brand: str | None = None,
        top_k: int = _DEFAULT_TOP_K,
    ) -> list[DocumentChunk]:
        """The ``top_k`` best-matching chunks, optionally filtered by metadata."""
        payload: dict[str, Any] = {"query": query, "top_k": top_k}
        metadata = {k: v for k, v in (("persona", persona), ("brand", brand)) if v}
        if metadata:
            payload["metadata"] = metadata
        with sentry_sdk.start_span(op="doc_mgmt.query", name="DocMgmt retrieval query"):
            t0 = time.monotonic()
            response = await self._request("POST", "/api/retrieval/query", json=payload)
            response.raise_for_status()
            results = response.json()["message"]["results"]
        logger.debug(
            "doc_mgmt.query latency_ms=%.0f results=%d",
            (time.monotonic() - t0) * 1000,
            len(results),
        )
        return [
            DocumentChunk(
                document_id=str(r["document_id"]),
                document_name=r.get("document_name"),
                text=r.get("text") or "",
                page_number=r.get("page_number"),
                score=r.get("score"),
                is_internal=r.get("is_internal"),
            )
            for r in results
        ]

    async def file_url(self, document_id: str) -> str | None:
        """A presigned link to the document's file; None if it is unknown."""
        with sentry_sdk.start_span(op="doc_mgmt.file_url", name="DocMgmt file url"):
            response = await self._request(
                "GET", f"/api/sdk/documents/{document_id}/file-url"
            )
            if response.status_code == 404:
                return None
            response.raise_for_status()
        file = response.json()["message"]["file"]
        return (file or {}).get("url")

    async def aclose(self) -> None:
        await self._http.aclose()
