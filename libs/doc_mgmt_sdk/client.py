import asyncio
import os
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import sentry_sdk

from libs.logging.logging import get_logger

logger = get_logger(__name__)

_DEFAULT_TOP_K = 7
_REQUEST_TIMEOUT = 30.0


class DocMgmtClient:
    """Async client for the Platform API retrieval endpoint.

    Manages JWT lifecycle automatically: token is fetched on first request,
    cached until refresh_at, and replaced transparently. A 401 mid-session
    (e.g. Redis eviction) triggers a single forced refresh before giving up.
    """

    def __init__(self, api_key: str, base_url: str) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._token: str | None = None
        self._refresh_at: datetime | None = None
        self._lock = asyncio.Lock()
        self._http = httpx.AsyncClient(timeout=_REQUEST_TIMEOUT)

    async def _fetch_token(self) -> None:
        logger.debug("doc_mgmt.token.fetching")
        response = await self._http.post(
            f"{self._base_url}/api/auth/token",
            headers={"X-API-Key": self._api_key},
        )
        response.raise_for_status()
        data = response.json()["message"]
        self._token = data["token"]
        self._refresh_at = datetime.fromisoformat(data["refresh_at"])
        logger.info("doc_mgmt.token.issued refresh_at=%s", self._refresh_at)

    async def _ensure_token(self) -> str:
        now = datetime.now(UTC)
        if self._token and self._refresh_at and now < self._refresh_at:
            return self._token
        async with self._lock:
            now = datetime.now(UTC)
            if self._token and self._refresh_at and now < self._refresh_at:
                return self._token
            await self._fetch_token()
        return self._token  # type: ignore[return-value]

    async def _force_refresh(self) -> str:
        async with self._lock:
            self._token = None
            self._refresh_at = None
            await self._fetch_token()
        return self._token  # type: ignore[return-value]

    async def query(
        self,
        query: str,
        persona: str | None = None,
        brand: str | None = None,
        top_k: int = _DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        """Query the retrieval API and return a list of chunk result dicts."""
        token = await self._ensure_token()

        payload: dict[str, Any] = {"query": query, "top_k": top_k}
        metadata: dict[str, str] = {}
        if persona:
            metadata["persona"] = persona
        if brand:
            metadata["brand"] = brand
        if metadata:
            payload["metadata"] = metadata

        logger.debug(
            "doc_mgmt.query query=%r persona=%s brand=%s top_k=%d",
            query,
            persona,
            brand,
            top_k,
        )

        with sentry_sdk.start_span(
            op="doc_mgmt.query", name="DocMgmt retrieval query"
        ) as span:
            span.set_data("query", query)
            span.set_data("top_k", top_k)
            if persona:
                span.set_data("persona", persona)
            if brand:
                span.set_data("brand", brand)

            t0 = time.monotonic()
            response = await self._http.post(
                f"{self._base_url}/api/retrieval/query",
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
            )

            if response.status_code == 401:
                logger.warning("doc_mgmt.token.expired forcing refresh")
                token = await self._force_refresh()
                t0 = time.monotonic()
                response = await self._http.post(
                    f"{self._base_url}/api/retrieval/query",
                    headers={"Authorization": f"Bearer {token}"},
                    json=payload,
                )

            response.raise_for_status()
            results = response.json()["message"]["results"]
            span.set_data("results", len(results))

        logger.debug(
            "doc_mgmt.query latency_ms=%.0f status=%d results=%d",
            (time.monotonic() - t0) * 1000,
            response.status_code,
            len(results),
        )
        return results

    async def get_document_file_url(self, document_id: str) -> dict[str, Any] | None:
        """Fetch a presigned file URL for a document by ID. Returns None if the document is not found."""
        token = await self._ensure_token()

        with sentry_sdk.start_span(
            op="doc_mgmt.file_url", name="DocMgmt file url"
        ) as span:
            span.set_data("document_id", document_id)

            t0 = time.monotonic()
            response = await self._http.get(
                f"{self._base_url}/api/sdk/documents/{document_id}/file-url",
                headers={"Authorization": f"Bearer {token}"},
            )

            if response.status_code == 401:
                logger.warning("doc_mgmt.token.expired forcing refresh")
                token = await self._force_refresh()
                t0 = time.monotonic()
                response = await self._http.get(
                    f"{self._base_url}/api/sdk/documents/{document_id}/file-url",
                    headers={"Authorization": f"Bearer {token}"},
                )

            if response.status_code == 404:
                span.set_data("found", False)
                return None

            response.raise_for_status()
            file_data = response.json()["message"]["file"]
            span.set_data("found", file_data is not None)

        logger.debug(
            "doc_mgmt.file_url latency_ms=%.0f status=%d document_id=%s",
            (time.monotonic() - t0) * 1000,
            response.status_code,
            document_id,
        )
        return file_data

    async def aclose(self) -> None:
        await self._http.aclose()


def use_doc_mgmt() -> bool:
    return os.getenv("USE_DOC_MGMT", "false").lower() == "true"


_client: DocMgmtClient | None = None


def get_doc_mgmt_client() -> DocMgmtClient:
    global _client
    if _client is None:
        api_key = os.environ["DOC_MGMT_PRODUCT_KEY"]
        base_url = os.environ.get("DOC_MGMT_URL", "http://localhost:8005")
        _client = DocMgmtClient(api_key=api_key, base_url=base_url)
    return _client
