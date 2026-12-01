"""TEMPORARY: audit every AAD /token exchange attempt.

Copied as-is from ``libs.commons.auth.aad_token_audit`` (plus the audit
context ``AADAuth._post_token`` builds, in ``code_exchange_hooks``). Writes
one ``user_management_audit_trail`` row per call (event_type
``AAD_TOKEN_EXCHANGE``), success or failure, so AADSTS failures (e.g. 53009
"Application needs to enforce Intune protection policies") can be diagnosed
from the DB with AAD's trace/correlation ids plus our own traceback in
``details``. Remove this module and its use in ``services/login.py`` once the
investigation is closed (and DELETE the rows).

Guarantees for the auth path:
- never raises: event building and scheduling are wrapped, and the insert
  (``AuditTrailRepository.log_event``) swallows its own errors;
- never blocks: tenant lookup + insert run on a worker thread in a
  fire-and-forget task, each in its own transaction (as each old call
  opened its own DB session);
- never stores secrets: token/code/secret keys are redacted and JWT-shaped
  strings are scrubbed from every free-text field.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import traceback
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

from libs.logging.logging import get_logger

from control_plane.auth.repositories.audit_trail import AuditTrailRepository
from control_plane.config import get_settings
from control_plane.database import engine
from control_plane.tenancy.domain.tenant_context import canonical_tenant_name
from control_plane.tenancy.repositories.tenants import TenantRepository
from control_plane.tenancy.services.client_config import (
    client_names,
    load_client_config,
)

logger = get_logger(__name__)

EVENT_TYPE = "AAD_TOKEN_EXCHANGE"
ACTOR_ROLE = "AAD_LOGIN"
_ACTIONS = {
    "authorization_code": "LOGIN",
    "refresh_token": "REFRESH",
    "password": "ROPC",
}
_SECRET_KEYS = frozenset(
    {
        "access_token",
        "id_token",
        "refresh_token",
        "code",
        "client_secret",
        "code_verifier",
        "password",
        "client_assertion",
        "assertion",
    }
)
_JWT_RE = re.compile(r"eyJ[\w-]+\.[\w-]+\.[\w-]*")
_MAX_TEXT = 20_000
_REDACTED = "[REDACTED]"

# Strong refs so in-flight fire-and-forget writes aren't garbage-collected.
_pending: set[asyncio.Task] = set()
# tenant_name -> tenants.id. A deployment serves one tenant, so this costs one
# lookup per process (off the auth path, on the worker thread).
_tenant_ids: dict[str, uuid.UUID] = {}


def _canonical(tenant_name: str) -> str:
    """The name with any client's alias resolved, as the old lookup did."""
    aliases: dict[str, str] = {}
    for name in client_names():
        aliases.update(load_client_config(name).alias_map())
    return canonical_tenant_name(tenant_name, aliases)


def _text(value: Any, limit: int = _MAX_TEXT) -> str | None:
    if value is None:
        return None
    return _JWT_RE.sub(_REDACTED, str(value))[:limit]


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _REDACTED if k in _SECRET_KEYS else _sanitize(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize(v) for v in value]
    if isinstance(value, str):
        return _text(value)
    return value


def _json_body(response: Any | None) -> dict | None:
    try:
        body = response.json() if response is not None else None
    except Exception:
        return None
    return body if isinstance(body, dict) else None


def _unverified_jwt_claims(token: str | None) -> dict:
    """Identity claims for the audit row only -- never used for authz."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
        return claims if isinstance(claims, dict) else {}
    except Exception:
        return {}


def build_audit_event(
    *,
    flow: str,
    started: float,
    response: Any | None,
    exc: BaseException | None = None,
    id_token: str | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ``log_event`` kwargs (all but tenant_id) for one attempt.

    ``response`` is the ``httpx.Response`` (or ``None`` if none came back).
    """
    details: dict[str, Any] = {k: _text(v) for k, v in (context or {}).items()}
    details.update(
        grant_type=flow,
        tenant_name=get_settings().deployment.tenant_name,
        duration_ms=int((time.monotonic() - started) * 1000),
        http_status=getattr(response, "status_code", None),
    )
    headers = response.headers if response is not None else {}
    details.update(
        aad_trace_id=_text(headers.get("x-ms-request-id")),
        aad_correlation_id=_text(headers.get("client-request-id")),
        aad_ests_server=_text(headers.get("x-ms-ests-server")),
        aad_response_date=_text(headers.get("date")),
    )
    error_message = None

    if exc is None:
        claims = _unverified_jwt_claims(id_token)
        details["oid"] = _text(claims.get("oid")) or details.get("oid")
        details["upn"] = _text(
            claims.get("preferred_username") or claims.get("upn")
        ) or details.get("upn")
    else:
        body = _json_body(response)
        if body is not None:
            codes = body.get("error_codes")
            details.update(
                error=_text(body.get("error")),
                error_description=_text(body.get("error_description")),
                error_codes=codes if isinstance(codes, list) else None,
                # Body ids win; the response headers are the fallback.
                aad_trace_id=_text(body.get("trace_id")) or details["aad_trace_id"],
                aad_correlation_id=_text(body.get("correlation_id"))
                or details["aad_correlation_id"],
                aad_timestamp=_text(body.get("timestamp")),
                suberror=_text(body.get("suberror")),
                claims=_text(body.get("claims")),
                raw_response=_sanitize(body),
            )
        elif response is not None:
            details["raw_response"] = _text(response.text)
        details.update(
            exception_type=type(exc).__name__,
            exception_message=_text(exc),
            stack_trace=_text("".join(traceback.format_exception(exc))),
        )
        # Short, human-scannable: AAD's own description when there is one.
        error_message = _text(
            (details.get("error_description") or str(exc)).split("\n")[0], 500
        )

    return {
        "event_type": EVENT_TYPE,
        "action": _ACTIONS.get(flow, flow.upper()),
        "actor_user_id": _text(details.get("upn") or details.get("oid"), 255)
        or "unknown",
        "actor_role": ACTOR_ROLE,
        "status": "SUCCESS" if exc is None else "FAILURE",
        "details": details,
        "error_message": error_message,
        "actor_ip": _text(details.get("client_ip"), 100),
    }


class AadTokenAudit:
    def __init__(
        self, *, transaction: Callable[[], AbstractContextManager[Any]] | None = None
    ) -> None:
        self._transaction = transaction or engine.transaction

    def _resolve_tenant_id(self, tenant_name: str | None) -> uuid.UUID | None:
        if not tenant_name:
            return None
        if tenant_name not in _tenant_ids:
            canonical = _canonical(tenant_name)
            if not canonical:
                return None
            with self._transaction() as session:
                tenant_id = TenantRepository(session).get_id_by_name(canonical)
            if tenant_id is None:
                return None
            _tenant_ids[tenant_name] = tenant_id
        return _tenant_ids[tenant_name]

    def _write(self, event: dict[str, Any]) -> None:
        try:
            tenant_name = event["details"].get("tenant_name")
            tenant_id = self._resolve_tenant_id(tenant_name)
            if tenant_id is None:
                logger.warning(
                    "AAD token exchange audit skipped: tenant %r not found",
                    tenant_name,
                )
                return

            with self._transaction() as session:
                AuditTrailRepository(session).log_event(
                    tenant_id=str(tenant_id), **event
                )
        except Exception:
            logger.warning("AAD token exchange audit write failed", exc_info=True)

    def record_aad_token_exchange(self, **kwargs: Any) -> None:
        """Build and persist an audit row in the background. Never raises.

        Accepts the keyword arguments of :func:`build_audit_event`.
        """
        try:
            event = build_audit_event(**kwargs)
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                self._write(event)
                return
            task = loop.create_task(asyncio.to_thread(self._write, event))
            _pending.add(task)
            task.add_done_callback(_pending.discard)
        except Exception:
            logger.warning("AAD token exchange audit skipped", exc_info=True)

    def code_exchange_hooks(
        self,
        redirect_uri: str,
        *,
        user_agent: str | None = None,
        client_ip: str | None = None,
    ) -> tuple[dict[str, str], Callable[..., None]]:
        """``(headers, on_response)`` for ``AzureAdConnector.exchange_code``.

        As ``AADAuth._post_token`` did: a fresh ``client-request-id`` is sent
        to (and echoed by) AAD, so every row -- success included -- has an id
        Microsoft support can look up; the attempt is audited either way.
        """
        aad = get_settings().auth.aad
        client_request_id = str(uuid.uuid4())
        audit = {
            "flow": "authorization_code",
            "started": time.monotonic(),
            "context": {
                "aad_tenant_id": aad.tenant_id,
                "client_id": aad.client_id,
                "client_request_id": client_request_id,
                "redirect_uri": redirect_uri,
                "user_agent": user_agent,
                "client_ip": client_ip,
            },
        }
        headers = {
            "client-request-id": client_request_id,
            "return-client-request-id": "true",
        }

        def on_response(response, exc, tokens) -> None:
            if exc is not None:
                self.record_aad_token_exchange(response=response, exc=exc, **audit)
            else:
                self.record_aad_token_exchange(
                    response=response, id_token=tokens.id_token, **audit
                )

        return headers, on_response
