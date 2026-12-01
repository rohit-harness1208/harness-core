"""Amazon SNS mobile push: register devices and publish APNS messages.

A device token is registered as an SNS platform endpoint; the endpoint ARN is
what gets stored and later published to. Without a platform application ARN
(local/dev), publishes are simulated.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import boto3
from botocore.exceptions import ClientError
from libs.logging.logging import get_logger

from control_plane.config import get_settings

logger = get_logger(__name__)

_ENDPOINT_ARN = re.compile(r"(arn:aws:sns:[^:]+:[^:]+:endpoint/[^/]+/[^/]+/[^/\s]+)")


@dataclass(frozen=True)
class PushResult:
    """Outcome of publishing to one endpoint."""

    endpoint_arn: str
    success: bool
    message_id: str | None = None
    error: str | None = None
    error_code: str | None = None
    simulated: bool = False


class SnsPushSender:
    def __init__(self, client: Any = None) -> None:
        self._client = client
        self._application_arn = (
            get_settings().notifications.sns_platform_application_arn
        )

    @cached_property
    def _sns(self):
        return self._client or boto3.client("sns")

    def register_device(self, device_token: str) -> str:
        """Create (or re-enable) the platform endpoint for a device; its ARN."""
        try:
            return self._create_endpoint(device_token)
        except ClientError as e:
            if not (
                e.response["Error"]["Code"] == "InvalidParameter"
                and "already exists" in str(e)
            ):
                logger.error("SNS endpoint creation failed: %s", e)
                raise
            match = _ENDPOINT_ARN.search(str(e))
            if not match:
                logger.error("Could not extract endpoint ARN from error: %s", e)
                raise
            existing_arn = match.group(1)
        try:
            attrs = self._sns.get_endpoint_attributes(EndpointArn=existing_arn).get(
                "Attributes", {}
            )
            if (
                attrs.get("Enabled", "true").lower() != "true"
                or attrs.get("Token", "") != device_token
            ):
                self._sns.set_endpoint_attributes(
                    EndpointArn=existing_arn,
                    Attributes={"Enabled": "true", "Token": device_token},
                )
                logger.info("Updated SNS endpoint attributes: %s", existing_arn)
            return existing_arn
        except ClientError as update_error:
            logger.warning("Failed to update existing endpoint: %s", update_error)
            self._sns.delete_endpoint(EndpointArn=existing_arn)
            time.sleep(0.5)
            return self._create_endpoint(device_token)

    def _create_endpoint(self, device_token: str) -> str:
        response = self._sns.create_platform_endpoint(
            PlatformApplicationArn=self._application_arn,
            Token=device_token,
            Attributes={"Enabled": "true"},
        )
        logger.info("Created SNS endpoint: %s", response["EndpointArn"])
        return response["EndpointArn"]

    def publish(
        self,
        endpoint_arn: str,
        title: str,
        body: str,
        data: dict[str, Any] | None = None,
        ios_sound: str = "default",
    ) -> PushResult:
        """Send one APNS notification; ``data`` rides along in the payload.

        A ``url`` in ``data`` (or ``data["params"]``) becomes the tap target.
        """
        data = data or {}
        apns: dict[str, Any] = {
            "aps": {
                "alert": f"{title}: {body}" if body else title,
                "sound": ios_sound,
                "content-available": 1,
            }
        }
        nav_url = data.get("url") or (data.get("params") or {}).get("url")
        if nav_url:
            apns["nav"] = {"url": nav_url}
        apns.update(data)
        message = {"default": body or title, "APNS": json.dumps(apns)}

        if not self._application_arn:
            return PushResult(endpoint_arn, success=True, simulated=True)
        try:
            response = self._sns.publish(
                TargetArn=endpoint_arn,
                Message=json.dumps(message),
                MessageStructure="json",
            )
        except ClientError as e:
            return PushResult(
                endpoint_arn,
                success=False,
                error=f"Failed to publish to SNS: {e}",
                error_code=e.response.get("Error", {}).get("Code"),
            )
        return PushResult(
            endpoint_arn, success=True, message_id=response.get("MessageId")
        )
