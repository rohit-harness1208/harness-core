"""Amazon SES v2: send a rendered email.

Credentials: ``SES_AWS_ACCESS_KEY_ID`` / ``SES_AWS_SECRET_ACCESS_KEY`` when
both are set, otherwise boto3's default chain (IAM role, ...). Region:
``SES_AWS_REGION``, else ``AWS_REGION``.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any

import boto3

from control_plane.config import get_settings


class SesEmailSender:
    def __init__(self, client: Any = None) -> None:
        self._client = client

    @cached_property
    def _ses(self):
        if self._client is not None:
            return self._client
        settings = get_settings()
        ses = settings.notifications
        region = ses.ses_region or settings.aws.region
        if ses.ses_access_key_id and ses.ses_secret_access_key:
            return boto3.client(
                "sesv2",
                region_name=region,
                aws_access_key_id=ses.ses_access_key_id,
                aws_secret_access_key=ses.ses_secret_access_key.get_secret_value(),
            )
        return boto3.client("sesv2", region_name=region)

    def send(
        self,
        sender: str,
        to: list[str],
        subject: str,
        text_body: str,
        html_body: str,
    ) -> str:
        """Send the email; SES's message id.

        Charset is explicit: SES v2 does not default to UTF-8, so non-ASCII
        characters would otherwise be rejected or garbled.
        """
        response = self._ses.send_email(
            FromEmailAddress=sender,
            Destination={"ToAddresses": to},
            Content={
                "Simple": {
                    "Subject": {"Data": subject, "Charset": "UTF-8"},
                    "Body": {
                        "Text": {"Data": text_body, "Charset": "UTF-8"},
                        "Html": {"Data": html_body, "Charset": "UTF-8"},
                    },
                }
            },
        )
        return response.get("MessageId", "")
