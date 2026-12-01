"""CompositeWriter — the generic WRITE *transport*, driven by WriteTransport.

Purely how a pre-shaped payload is sent — never how it's shaped (that's tenant-owned;
see each tenant's ``write_envelope``). Two mechanisms, selected by config:

- ``auth.mechanism = "oauth"`` → submit over the read connection's Salesforce
  composite endpoint (reuses the existing Crm client submit).
- ``auth.mechanism = "api_key"`` → POST the payload to the configured url with an
  api-key header (e.g. a tenant's write broker).

Both return the normalized ``{"response", "summary"}`` shape.

Copied from ``integrations/v2/adapters/write/composite_writer.py``. Changes:
``CRM_WRITE_TIMEOUT_S`` and the dev proxy (``CRM_WRITE_PROXY_URL`` /
``_API_KEY``) come from Settings ``crm.*``, read when used (``_timeout_s()``)
instead of at import; imports point at this feature's copies.
"""

import asyncio
import base64
import hashlib
import json
from typing import Awaitable, Callable

import httpx
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.connectors.crm.crm import response_normalizer
from control_plane.features.call_logging.domain.models.write_transport import (
    WriteTransport,
)
from control_plane.features.call_logging.domain.ports.crm_writer import (
    CompositeWriterPort,
)

logger = get_logger(__name__)

# Transient 5xx (a flaky proxy/gateway) → retry with backoff. 4xx are real errors
# (validation, hash mismatch) and are never retried.
_MAX_ATTEMPTS = 3
_RETRY_BACKOFF_S = 0.7


# ExternalWriter writes — especially UPDATES — can be slow; the broker/proxy round-trip
# needs headroom. Configurable; default 90s (was a too-tight 30s that timed out
# on edits). CRM_WRITE_TIMEOUT_S overrides per-env.
def _timeout_s() -> float:
    """``float(CRM_WRITE_TIMEOUT_S)``, default 90: the same parse (and the same
    ValueError on a blank or invalid value) as the old module's import."""
    return float(get_settings().crm.write_timeout_s)


class CompositeWriter(CompositeWriterPort):
    def __init__(
        self,
        transport: WriteTransport,
        sf_submit: Callable[[dict], Awaitable[dict]],
    ):
        # ``sf_submit`` is the read connection's OAuth composite submit (returns
        # {"response","summary"}), used for the oauth mechanism only.
        self._transport = transport
        self._sf_submit = sf_submit

    async def submit(self, payload: dict, meta: dict) -> dict:
        if self._transport.mechanism == "api_key":
            return await self._post_api_key(payload, meta)
        # OAuth (direct-to-SF) path: still surface the exact serialized request bytes
        # so the S3 logger stores byte-identical content (no checksum on this path).
        logger.debug("[composite_writer] → SF composite submit | payload=%s", payload)
        result = await self._sf_submit(payload)
        logger.debug("[composite_writer] SF composite submit result=%s", result)
        if isinstance(result, dict) and "request_bytes" not in result:
            result["request_bytes"] = json.dumps(
                payload, separators=(",", ":"), sort_keys=True
            ).encode("utf-8")
        return result

    async def _post_api_key(self, payload: dict, meta: dict) -> dict:
        headers = _api_key_headers(self._transport.auth)
        # Serialize ONCE to canonical bytes and send those exact bytes (content=), so
        # any body-integrity checksum is computed over precisely what goes on the wire
        # — never a re-serialized copy (the classic hash-mismatch bug).
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        proxy = _dev_proxy()
        # The broker requires a body-integrity checksum (X-Content-SHA256) in the
        # request headers that reach it — on BOTH paths. It's computed over the exact
        # canonical `body` bytes; the proxy forwards those bytes verbatim (we send the
        # body as a raw string, not a re-serialized object — see below), so the digest
        # matches what the broker hashes.
        checksum_digest = None
        if self._transport.checksum:
            name, digest = _checksum_header(self._transport.checksum, body)
            headers[name] = digest
            checksum_digest = digest

        logger.info(
            "[composite_writer] → POST %s | session=%s | checksum=%s",
            self._transport.url,
            (meta or {}).get("session_id"),
            checksum_digest,
        )
        # Full request body — carries HCP PII, and at INFO it floods the log on every
        # submit. Kept at DEBUG rather than deleted: S3 logging of the same body has
        # repeatedly proven unreliable (silent failures on an expired/misconfigured
        # AWS credential leave NO record anywhere of what was actually sent), so this
        # is still the only dependable place to see it when diagnosing a guard-rail
        # rejection — raise the level and re-submit. Headers omitted (API key).
        logger.debug("[composite_writer] request body=%s", body.decode("utf-8"))

        # LOCAL DEV ONLY: when a dev proxy is configured (broker needs VPN), wrap the
        # request in the proxy envelope; otherwise POST straight to the broker.
        if proxy:
            proxy_url, proxy_key = proxy
            target = proxy_url
            content = json.dumps(
                {
                    "url": self._transport.url,
                    "method": "POST",
                    "headers": headers,
                    # Forward the body as the EXACT canonical string we checksummed
                    # (not a parsed object the proxy would re-serialize) so the broker
                    # hashes byte-identical content and X-Content-SHA256 validates.
                    "body": body.decode("utf-8"),
                },
                separators=(",", ":"),
            ).encode("utf-8")
            send_headers = {
                "content-type": "application/json",
                "X-Proxy-Api-Key": proxy_key,
            }
            via_proxy = True
        else:
            target, content, send_headers, via_proxy = (
                self._transport.url,
                body,
                headers,
                False,
            )
        try:
            async with httpx.AsyncClient(timeout=_timeout_s()) as http:
                resp = await http.post(target, content=content, headers=send_headers)
                for attempt in range(2, _MAX_ATTEMPTS + 1):
                    if resp.status_code < 500:
                        break  # 2xx/4xx are final; only 5xx is transient
                    logger.warning(
                        "[composite_writer] %s returned %s (attempt %d/%d) — retrying",
                        target,
                        resp.status_code,
                        attempt - 1,
                        _MAX_ATTEMPTS,
                    )
                    await asyncio.sleep(_RETRY_BACKOFF_S * (attempt - 1))
                    resp = await http.post(
                        target, content=content, headers=send_headers
                    )
                raw_text = resp.text
        except httpx.TimeoutException as e:
            # Don't blow up with an empty ReadTimeout — surface a clear failure the UI
            # can show (and the caller records). NOTE: the CRM may still have applied
            # the write server-side after we gave up.
            logger.error(
                "[composite_writer] WRITE TIMEOUT after %ss → %s | session=%s | %r",
                _timeout_s(),
                target,
                (meta or {}).get("session_id"),
                e,
            )
            message = f"CRM did not respond within {int(_timeout_s())}s (timeout)."
            return {
                "response": {},
                "summary": {
                    "total": 0,
                    "succeeded": [],
                    "failed": [],
                    "all_succeeded": False,
                },
                "raw": {"error": "timeout", "message": message},
                "http_status": 504,
                "request_bytes": body,
                "checksum": checksum_digest,
            }
        # We do NOT raise on a non-2xx here, so the broker's error payload (e.g. hash
        # mismatch, validation errors) is captured and surfaced instead of being lost.
        try:
            raw = json.loads(raw_text) if raw_text else {}
        except json.JSONDecodeError:
            raw = {"_raw": raw_text}
        logger.info(
            "[composite_writer] %s → %s | session=%s",
            target,
            resp.status_code,
            (meta or {}).get("session_id"),
        )
        # Full response body. On a FAILURE this is the guard-rail check's own error
        # detail (missing_fields / mismatched_fields, field names and all) and S3
        # persistence of it isn't dependable enough to be the only record — so it
        # stays at INFO there. A success body is just a wall of 204s per
        # sub-request, so that goes to DEBUG.
        if resp.status_code >= 400:
            logger.info("[composite_writer] response body=%s", raw)
        else:
            logger.debug("[composite_writer] response body=%s", raw)
        normalized = response_normalizer.normalize(raw)
        summary = response_normalizer.summarize(normalized)
        return {
            "response": normalized,
            "summary": summary,
            "raw": raw,  # full broker response (for surfacing)
            "http_status": resp.status_code,
            "request_bytes": body,  # exact checksummed bytes (for S3 logging)
            "checksum": checksum_digest,  # X-Content-SHA256 we sent (or None)
        }


def _api_key_headers(auth: dict) -> dict:
    header = (auth or {}).get("header") or "x-api-key"
    return {"content-type": "application/json", header: (auth or {}).get("key", "")}


def _dev_proxy() -> tuple[str, str] | None:
    """LOCAL DEV ONLY — the dev proxy (url, api_key) used to reach a broker that
    needs VPN. Active only when BOTH env vars are set, so it can never fire in prod.
    The proxy re-serializes the forwarded body, so the caller drops the body
    checksum on this path (see _post_api_key)."""
    crm = get_settings().crm
    url = crm.write_proxy_url
    key = (
        crm.write_proxy_api_key.get_secret_value() if crm.write_proxy_api_key else None
    )
    return (url, key) if url and key else None


def _checksum_header(spec: dict, body: bytes) -> tuple[str, str]:
    """(header_name, digest) for a body-integrity checksum, per the transport's spec.

    All broker-specifics are data: ``algorithm`` (e.g. "sha256"), ``header`` (e.g.
    "X-Content-SHA256"), ``encoding`` ("hex" lowercase, or "base64"). Digest is over
    the exact ``body`` bytes about to be sent."""
    algorithm = (spec.get("algorithm") or "sha256").lower()
    header = spec.get("header") or "X-Content-SHA256"
    encoding = (spec.get("encoding") or "hex").lower()
    raw = hashlib.new(algorithm, body).digest()
    digest = (
        base64.b64encode(raw).decode("ascii")
        if encoding == "base64"
        else raw.hex()  # lowercase hex
    )
    return header, digest


def _redacted_headers(headers: dict) -> dict:
    """Headers for logging with any auth/key header value masked."""
    return {
        k: ("***" if "key" in k.lower() or "authorization" in k.lower() else v)
        for k, v in (headers or {}).items()
    }
