"""Machine callers: the partner API key, the proxy key and the voice webhook secret.

Each is a shared secret in one header compared with a stored value, nothing
more (no signature over the body, no replay protection). Copied from:

- ``partner_api.auth.verify_crm_read_api_key``: ``X-CRMREAD-API-KEY`` against
  the ``crm_read_api_key`` row (``{"api_key": ...}``) of the tenant named in
  the URL, stripped and lowercased; the expected key is cached in-process for
  60 seconds, misses included. 503 when the tenant has no key, 401 otherwise.
- ``proxy.routes.proxy``: ``X-Proxy-Api-Key`` against ``PROXY_API_KEY``. 503
  when unset, 401 otherwise.
- ``libs.vapi_utils.vapi_webhook_secret_validator``: ``X-Vapi-Secret`` against
  ``VAPI_WEBHOOK_SECRET`` (401 missing header, 500 unset, 401 wrong), and
  ``validate_acme_vox_header`` AS IS: it checks that
  ``acme_VOX_API_KEY`` is set but NEVER compares the caller's
  ``x-acme-secret`` with it (known security bug, kept; the old code has it
  commented out with a TODO), so any caller sending the vox headers passes.
- ``vapi.routes.vapi`` and ``workflow.routes.tools``: ``X-acme-Source:
  vox`` picks the vox check, anything else the VAPI secret.

Headers are passed as a mapping; lookups ignore case like Starlette's.
"""

from __future__ import annotations

import hmac
import threading
import time
from collections.abc import Mapping
from typing import Any, Protocol

from libs.logging.logging import get_logger

from control_plane.auth.domain.errors import (
    AccessCheckFailed,
    AuthError,
    InvalidCredentials,
    NotConfigured,
)
from control_plane.config import Settings, get_settings

logger = get_logger(__name__)

PARTNER_API_KEY_HEADER = "X-CRMREAD-API-KEY"
PROXY_API_KEY_HEADER = "X-Proxy-Api-Key"
VAPI_SECRET_HEADER = "X-Vapi-Secret"
acme_SOURCE_HEADER = "X-acme-Source"

CRM_READ_API_KEY_SETTING = "crm_read_api_key"
PARTNER_KEY_CACHE_TTL_SECONDS = 60

_cache_lock = threading.Lock()
# tenant_name -> (api_key or None, expires_at). A None entry is cached too,
# so a not-yet-configured tenant doesn't hit the DB on every request either.
_key_cache: dict[str, tuple[str | None, float]] = {}


def clear_partner_key_cache() -> None:
    """Forget cached partner keys (for tests)."""
    with _cache_lock:
        _key_cache.clear()


def header(headers: Mapping[str, str], name: str, default: Any = None) -> Any:
    """The first value of header ``name``, ignoring case."""
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return value
    return default


class TenantSettingReader(Protocol):
    """Tenancy's ``TenantSettingsService`` (only the tenant-named read is used)."""

    def get_setting_for_tenant_sync(
        self, tenant_name: str, setting_key: str
    ) -> dict[str, Any] | None: ...


class MachineAuthService:
    def __init__(
        self, tenant_settings: TenantSettingReader, settings: Settings | None = None
    ) -> None:
        self.tenant_settings = tenant_settings
        self._settings = settings

    @property
    def settings(self) -> Settings:
        return self._settings or get_settings()

    # ---------- partner API key ----------

    def _get_expected_key(self, tenant_name: str) -> str | None:
        now = time.monotonic()
        with _cache_lock:
            cached = _key_cache.get(tenant_name)
            if cached is not None and cached[1] > now:
                return cached[0]

        setting = self.tenant_settings.get_setting_for_tenant_sync(
            tenant_name, CRM_READ_API_KEY_SETTING
        )
        expected_key = (setting or {}).get("api_key")

        with _cache_lock:
            _key_cache[tenant_name] = (
                expected_key,
                now + PARTNER_KEY_CACHE_TTL_SECONDS,
            )
        return expected_key

    def verify_partner_api_key(self, tenant_name: str, api_key: str | None) -> None:
        # Must match the exact normalization the CRM-read service applies to
        # this same path param, so the key and the data resolve one tenant.
        tenant_name = (tenant_name or "").strip().lower()
        expected_key = self._get_expected_key(tenant_name)

        if not expected_key:
            logger.error(
                "partner CRM-read endpoint called but tenant '%s' has no '%s' "
                "tenant_settings row configured; refusing the request.",
                tenant_name,
                CRM_READ_API_KEY_SETTING,
            )
            raise NotConfigured("CRM read API is not configured.")

        if not api_key or not hmac.compare_digest(
            api_key.encode(), expected_key.encode()
        ):
            raise InvalidCredentials("Invalid or missing API key.")

    # ---------- proxy key ----------

    def verify_proxy_key(self, api_key: str | None) -> None:
        secret = self.settings.auth.proxy_api_key
        expected_key = secret.get_secret_value() if secret else None
        if not expected_key:
            logger.error(
                "Proxy endpoint called but PROXY_API_KEY is not configured; "
                "refusing the request."
            )
            raise NotConfigured("Proxy is not configured.")

        if not api_key or not hmac.compare_digest(
            api_key.encode(), expected_key.encode()
        ):
            raise InvalidCredentials("Invalid or missing proxy API key.")

    # ---------- voice webhooks ----------

    def get_webhook_secret(self) -> str:
        """The VAPI webhook secret; 500 when it is not configured."""
        secret = self.settings.auth.vapi_webhook_secret
        webhook_secret = secret.get_secret_value() if secret else None
        if not webhook_secret:
            logger.error("VAPI_WEBHOOK_SECRET environment variable is not configured")
            raise NotConfigured("Webhook secret not configured", status_code=500)
        return webhook_secret

    def validate_webhook_secret(
        self, headers: Mapping[str, str], header_name: str = VAPI_SECRET_HEADER
    ) -> bool:
        """True when the header holds the webhook secret; raises otherwise."""
        try:
            received_secret = header(headers, header_name)
            if not received_secret:
                logger.warning(f"Missing {header_name} header in webhook request")
                raise InvalidCredentials(f"Missing {header_name} header")

            expected_secret = self.get_webhook_secret()

            if not _validate_simple_secret(received_secret, expected_secret):
                logger.warning(
                    "Invalid webhook secret received",
                    extra={
                        "header_name": header_name,
                        "received_secret_length": len(received_secret),
                        "expected_secret_length": len(expected_secret),
                    },
                )
                raise InvalidCredentials("Invalid webhook secret")

            logger.debug(
                "Webhook secret validation successful",
                extra={"header_name": header_name},
            )
            return True

        except AuthError:
            raise
        except Exception as e:
            logger.error(f"Error validating webhook secret: {str(e)}")
            raise AccessCheckFailed("Error validating webhook secret") from e

    def validate_acme_vox_header(self, headers: Mapping[str, str]) -> bool:
        """
        Validate voice-vendor webhook request headers.

        Expected headers:
            - X-acme-Source: "vox"
            - X-Request-Origin: "voice-vendor"
            - User-Agent: starts with "voice-vendor/"
            - X-acme-Environment: environment name

        KNOWN BUG, kept: the ``x-acme-secret`` header is read but never
        compared with ``acme_VOX_API_KEY``; only that the key is set.
        """
        try:
            acme_source = header(headers, acme_SOURCE_HEADER)
            acme_vox_secret = header(headers, "x-acme-secret")  # noqa: F841
            secret = self.settings.voice.acme_vox_api_key
            expected_acme_vox_secret = secret.get_secret_value() if secret else ""

            if not expected_acme_vox_secret:
                raise InvalidCredentials("Unauthorized")

            # TODO: Important enable back once we add in platform vox
            # if acme_vox_secret != expected_acme_vox_secret:
            #     raise InvalidCredentials("Unauthorized")

            if acme_source != "vox":
                logger.warning(f"Invalid X-acme-Source header: {acme_source}")
                raise InvalidCredentials(
                    "Invalid X-acme-Source header. Expected 'vox'"
                )

            request_origin = header(headers, "X-Request-Origin")
            if request_origin != "voice-vendor":
                logger.warning(f"Invalid X-Request-Origin header: {request_origin}")
                raise InvalidCredentials(
                    "Invalid X-Request-Origin header. Expected 'voice-vendor'"
                )

            user_agent = header(headers, "User-Agent", "")
            if not user_agent.startswith("voice-vendor/"):
                logger.warning(f"Invalid User-Agent header: {user_agent}")
                raise InvalidCredentials(
                    "Invalid User-Agent header. Expected to start with 'voice-vendor/'"
                )

            environment = header(headers, "X-acme-Environment")
            if not environment:
                logger.warning("Missing X-acme-Environment header")
                raise InvalidCredentials("Missing X-acme-Environment header")

            logger.debug(
                "voice-vendor header validation successful",
                extra={"environment": environment},
            )
            return True

        except AuthError:
            raise
        except Exception as e:
            logger.error(f"Error validating voice-vendor headers: {str(e)}")
            raise AccessCheckFailed("Error validating voice-vendor headers") from e

    def verify_voice_request(self, headers: Mapping[str, str]) -> None:
        """The voice routes' branch: vox headers when ``X-acme-Source`` is
        exactly ``vox``, else the VAPI webhook secret."""
        if header(headers, acme_SOURCE_HEADER) == "vox":
            self.validate_acme_vox_header(headers)
        else:
            self.validate_webhook_secret(headers)


def _validate_simple_secret(received_secret: str, expected_secret: str) -> bool:
    """Timing-safe string compare; any error (e.g. non-ASCII) is a mismatch."""
    try:
        return hmac.compare_digest(expected_secret, received_secret)
    except Exception as e:
        logger.debug(f"Simple secret validation failed: {str(e)}")
        return False
