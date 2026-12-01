"""CrmCallS3Logger — v2-owned S3 logging of post-call CRM writes.

A fresh implementation (no dependency on the v1 ``PostCallS3Logger`` in
``libs/integrations/crm/crm_post_call.py``, which will be deprecated) that
keeps the **same on-disk layout** so both eras write to one bucket structure:

    {prefix}/{provider}/{session_id}/
        request/composite_<ts>.json     ← canonical Salesforce composite
        request/payload_<ts>.json       ← the transport payload actually sent
                                          (ExternalWriter signal envelope | SF composite)
        response/response_<ts>.json     ← CRM response
        detailed_records/<ts>/<record_id>.json   ← one file per created/updated
                                          record, named by its own Salesforce id
                                          (falls back to referenceId if a failed
                                          entry has no id) — not one combined blob
        detailed_records/<ts>/_index.json        ← {total, all_succeeded, record_count}
        metadata.json                   ← rolling {attempts:[...]} audit trail

Every Save/Submit press appends timestamped files (full history); ``metadata.json``
accumulates one entry per attempt. The SQL ``crm_call_records`` row (elsewhere) is
the single latest-state pointer.

Bucket resolves from ``AWS_S3_INTEGRATIONS_BUCKET`` (per-env), overridable by the
caller. All methods are synchronous (boto3) and best-effort at the call site — the
persistence adapter wraps them so a logging failure never blocks a CRM submit.

Copied from ``integrations/v2/adapters/persistence/crm_call_s3_logger.py``.
Changes: the default bucket is Settings ``crm.integrations_bucket``
(``AWS_S3_INTEGRATIONS_BUCKET``).
"""

import json
import time
from typing import Any

from libs.logging.logging import get_logger

from control_plane.config import get_settings

logger = get_logger(__name__)

S3_PREFIX = "post-call-crm-logging"


class CrmCallS3Logger:
    def __init__(
        self,
        session_id: str,
        provider: str = "crm_crm",
        bucket: str | None = None,
        s3_client: Any | None = None,
    ):
        self.session_id = session_id
        self.bucket = bucket or get_settings().crm.integrations_bucket
        self.base_path = f"{S3_PREFIX}/{provider}/{session_id}"
        self._s3 = s3_client  # injectable for tests; lazily built otherwise

    @property
    def client(self):
        if self._s3 is None:
            import boto3

            self._s3 = boto3.client("s3")
        return self._s3

    @staticmethod
    def _ts_ms() -> int:
        return int(time.time() * 1000)

    def _put(self, key: str, obj: Any) -> str:
        body = json.dumps(obj, indent=2, default=str)
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=body,
            ContentType="application/json",
        )
        logger.debug("[crm_call_s3] wrote s3://%s/%s", self.bucket, key)
        return key

    def log_request(
        self,
        composite: dict | None,
        payload: dict | None,
        frontend_request: dict | None = None,
    ) -> tuple[str | None, str | None, str | None]:
        """Persist all request forms; returns (composite_key, payload_key,
        frontend_request_key). ``frontend_request`` is the raw {values, context}
        the FE sent us, as received — independent of composite/payload (OUR
        transformed shapes sent onward to the CRM), so it survives even when a
        mapping/enrichment error means composite/payload were never built."""
        ts = self._ts_ms()
        composite_key = payload_key = frontend_request_key = None
        if composite is not None:
            composite_key = self._put(
                f"{self.base_path}/request/composite_{ts}.json", composite
            )
        if payload is not None:
            payload_key = self._put(
                f"{self.base_path}/request/payload_{ts}.json", payload
            )
        if frontend_request is not None:
            frontend_request_key = self._put(
                f"{self.base_path}/request/frontend_request_{ts}.json",
                frontend_request,
            )
        return composite_key, payload_key, frontend_request_key

    def log_response(self, response: Any) -> str:
        return self._put(
            f"{self.base_path}/response/response_{self._ts_ms()}.json",
            {"session_id": self.session_id, "response": response},
        )

    def log_detailed_records(self, detailed: Any) -> str:
        """One JSON file per record — named by its own Salesforce id (``body.id``),
        not the composite's positional ``referenceId`` — under a single per-attempt
        folder, instead of one combined blob. Lets a specific record's write result
        be found directly (e.g. s3://.../detailed_records/<ts>/a04WF....json)
        without downloading and grepping through every attempt's whole response.
        Returns the folder path (not a single file key)."""
        folder = f"{self.base_path}/detailed_records/{self._ts_ms()}"
        entries = [
            *((detailed or {}).get("succeeded") or []),
            *((detailed or {}).get("failed") or []),
        ]
        for i, entry in enumerate(entries):
            entry = entry if isinstance(entry, dict) else {}
            body = entry.get("body") if isinstance(entry.get("body"), dict) else {}
            # A failed entry has no created id — fall back to its referenceId (still
            # unique within one submit), then the entry's position as a last resort.
            record_id = body.get("id") or entry.get("referenceId") or f"unknown_{i}"
            self._put(f"{folder}/{record_id}.json", entry)
        self._put(
            f"{folder}/_index.json",
            {
                "session_id": self.session_id,
                "total": (detailed or {}).get("total"),
                "all_succeeded": (detailed or {}).get("all_succeeded"),
                "record_count": len(entries),
            },
        )
        return folder

    def get_metadata(self) -> dict | None:
        try:
            resp = self.client.get_object(
                Bucket=self.bucket, Key=f"{self.base_path}/metadata.json"
            )
            return json.loads(resp["Body"].read())
        except Exception as e:  # NoSuchKey or transient — treat as "none yet"
            if "NoSuchKey" not in str(e):
                logger.debug("[crm_call_s3] metadata read miss: %s", e)
            return None

    def update_metadata(self, attempt: dict) -> None:
        """Append an attempt to the rolling ``metadata.json`` audit trail."""
        meta = self.get_metadata() or {
            "session_id": self.session_id,
            "total_attempts": 0,
            "final_status": "pending",
            "attempts": [],
        }
        attempt.setdefault("attempt_number", len(meta["attempts"]) + 1)
        meta["attempts"].append(attempt)
        meta["total_attempts"] = len(meta["attempts"])
        meta["final_status"] = attempt.get("status") or meta["final_status"]
        meta["last_attempt_at"] = attempt.get("timestamp")
        self._put(f"{self.base_path}/metadata.json", meta)
