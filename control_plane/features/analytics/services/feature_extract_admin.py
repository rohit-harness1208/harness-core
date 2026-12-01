"""Admin management of the feature-extraction JSON files in S3.

The files are the ones ``feature_extractor.load_features`` reads:
``<AWS_S3_FEATURE_EXTRACTION_BUCKET>/<use_case>.json`` (the env var may carry a
prefix, ``bucket/prefix``). The set of manageable files is the tenant's
configured ``feature_extraction_routing.use_cases`` — the same list the
extractor resolves — so the surface never lists the per-session
``<session_id>_features.json`` outputs that share the prefix, and a caller can
never address an arbitrary key.

Every upload first server-side copies the current object to
``<prefix>/backups/<use_case>/<use_case>_<UTC timestamp>.json`` and only then
overwrites it, so a bad upload can be rolled back from the backup list. Both
writes are S3 conditional requests on the ETag read at the start (copy:
``CopySourceIfMatch``; put: ``IfMatch``, or ``IfNoneMatch="*"`` for a first
upload), so of two concurrent uploads exactly one wins and the other gets 409 —
no version is ever overwritten without its backup.

boto3 is synchronous; every S3 call is hopped onto a thread.

Copied from ``feature_extract_admin/services/feature_extract_service.py``.
The S3 editing used the shared ``libs.aws.s3_browser`` client; since phase 8
the same boto3 calls go through ``S3Storage``'s pass-throughs on a client made
the same way (``connectors.storage.s3_browse.browse_storage``). Since client
packs step 5a the routing config, spec location, spec schema and spec cache
come from the tenant's pack's ``FeatureExtractionFiles`` (they were one
client's old extractor and routing modules, imported directly). A tenant that
is not a client, or whose pack has no feature files, has no use cases, as a
tenant without the routing block or config file had none; the other reads only
run for a tenant whose use case resolved, so they ask the same pack.
"""

import asyncio
import json
import math
import re
from datetime import datetime, timezone
from typing import Any, List, Optional, Tuple

from botocore.exceptions import ClientError
from libs.data_models.feature_extract.feature_extract_models import (
    FeatureFileBackup,
    FeatureFileBackupListing,
    FeatureFileContent,
    FeatureFileInfo,
    FeatureFileListing,
    FeatureFileUploadResult,
    FeatureFileValidation,
)
from libs.logging.logging import get_logger
from pydantic import ValidationError

from control_plane.connectors.storage.s3_browse import browse_storage
from control_plane.features.analytics.extension_points import FeatureExtractionFiles
from control_plane.tenancy import client_extensions

logger = get_logger(__name__)

BACKUP_DIR = "backups"
# Today's largest spec is well under 200 KB; 2 MiB leaves headroom while
# keeping a runaway paste from landing in the extractor's prompt.
MAX_FILE_BYTES = 2 * 1024 * 1024
# A request body may be at most this large; checked while streaming it in,
# before parsing, so an oversized paste is never fully read or parsed.
MAX_REQUEST_BYTES = 2 * MAX_FILE_BYTES
# Real specs nest well under 10 levels; this bounds recursion in validation,
# serialization and the UI's JSON viewer.
MAX_JSON_DEPTH = 64
# Backups are listed newest-first, which needs the whole prefix; cap it.
MAX_BACKUPS_LISTED = 500
_MAX_REPORTED_ERRORS = 50

_TENANT_RE = re.compile(r"^[a-z0-9_-]+$")
_BACKUP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.json$")
_NOT_FOUND_CODES = {"404", "NoSuchKey", "NotFound"}
# S3 answers a failed If-Match / If-None-Match with 412, or 409 when another
# conditional write to the same key is in flight.
_CONFLICT_CODES = {"412", "409", "PreconditionFailed", "ConditionalRequestConflict"}
_UPLOADED_BY_META = "uploaded-by"


class FeatureExtractNotConfiguredError(RuntimeError):
    """AWS_S3_FEATURE_EXTRACTION_BUCKET is unset/placeholder. Routes: 503."""


class UnknownUseCaseError(LookupError):
    """Not one of the tenant's configured use_cases. Routes: 404."""


class FeatureFileNotFoundError(LookupError):
    """The use_case's JSON (or the named backup) is not in S3. Routes: 404."""


class InvalidBackupNameError(ValueError):
    """The backup name failed validation. Routes: 400."""


class InvalidFeatureFileError(ValueError):
    """The upload does not validate against ``FeaturesFile``. Routes: 422."""

    def __init__(self, validation: FeatureFileValidation):
        self.validation = validation
        summary = "; ".join(validation.errors[:3]) or "invalid feature file"
        super().__init__(f"Invalid feature file: {summary}")


class FeatureFileTooLargeError(ValueError):
    """Serialized upload exceeds MAX_FILE_BYTES. Routes: 413."""


class StaleFeatureFileError(RuntimeError):
    """``expected_etag`` no longer matches the stored object. Routes: 409."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def configured_use_cases(tenant: str) -> List[Tuple[str, Optional[str], str]]:
    """``[(use_case, sub_ta, product_name), ...]`` from the tenant's routing
    config, in config order. Empty when the tenant has no feature-extraction
    routing (or no tenant config directory at all)."""
    if not tenant or not _TENANT_RE.match(tenant):
        return []
    try:
        files = client_extensions(tenant).get(FeatureExtractionFiles, None)
    except ModuleNotFoundError:
        files = None
    if files is None:
        return []

    try:
        cfg = files.routing_config()
    except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError):
        return []

    sub_ta_by_use_case: dict[str, str] = {}
    for sub_ta, sub_ta_def in (cfg.get("sub_tas") or {}).items():
        for uc in sub_ta_def.get("use_cases") or []:
            sub_ta_by_use_case.setdefault(uc, sub_ta)

    out: List[Tuple[str, Optional[str], str]] = []
    for uc, uc_def in (cfg.get("use_cases") or {}).items():
        out.append(
            (uc, sub_ta_by_use_case.get(uc), (uc_def or {}).get("product_name", ""))
        )
    return out


def _feature_files(tenant: str) -> FeatureExtractionFiles:
    """The tenant's pack's feature files (its use case already resolved)."""
    return client_extensions(tenant).get(FeatureExtractionFiles)


def _resolve_use_case(tenant: str, use_case: str) -> Tuple[str, Optional[str], str]:
    wanted = (use_case or "").strip().lower()
    for entry in configured_use_cases(tenant):
        if entry[0] == wanted:
            return entry
    raise UnknownUseCaseError(use_case)


def _location(tenant: str, use_case: str) -> Tuple[str, str]:
    """``(bucket, key)`` — delegated to the extractor so both sides agree."""
    try:
        bucket, key = _feature_files(tenant).s3_location(use_case)
    except ValueError as exc:
        raise FeatureExtractNotConfiguredError(
            "Feature extraction storage is not configured: "
            "AWS_S3_FEATURE_EXTRACTION_BUCKET is not set for this deployment."
        ) from exc
    if bucket.strip().lower() in {"", "not-provided", "none", "null"}:
        raise FeatureExtractNotConfiguredError(
            "Feature extraction storage is not configured: "
            "AWS_S3_FEATURE_EXTRACTION_BUCKET is not set for this deployment."
        )
    return bucket, key


def _backup_prefix(key: str, use_case: str) -> str:
    head, sep, _name = key.rpartition("/")
    base = f"{head}{sep}" if sep else ""
    return f"{base}{BACKUP_DIR}/{use_case}/"


def _backup_name(use_case: str, now: Optional[datetime] = None) -> str:
    ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{use_case}_{ts}.json"


def _clean_etag(value: Optional[str]) -> Optional[str]:
    return value.strip().strip('"') if value else None


def _iso_z(value: Any) -> Optional[str]:
    if not isinstance(value, datetime):
        return None
    dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_not_found(exc: ClientError) -> bool:
    code = str((exc.response or {}).get("Error", {}).get("Code", ""))
    return code in _NOT_FOUND_CODES


def _is_conflict(exc: ClientError) -> bool:
    code = str((exc.response or {}).get("Error", {}).get("Code", ""))
    status = str(
        (exc.response or {}).get("ResponseMetadata", {}).get("HTTPStatusCode", "")
    )
    return code in _CONFLICT_CODES or status in {"409", "412"}


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def loads_strict(text: str | bytes) -> Any:
    """``json.loads`` that rejects ``NaN`` / ``Infinity`` (Python accepts them;
    standard JSON — and the API's own JSON encoder — does not) and turns
    pathological nesting into a ``ValueError`` instead of a ``RecursionError``."""
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError("JSON is nested too deeply") from exc


def _shape_errors(content: Any) -> List[str]:
    """Structural limits the schema cannot express: nesting depth and
    non-finite numbers (``NaN`` would be stored, then 500 on every read)."""
    stack: List[Tuple[Any, int, str]] = [(content, 1, "<root>")]
    while stack:
        value, depth, where = stack.pop()
        if isinstance(value, float) and not math.isfinite(value):
            return [f"{where}: NaN and Infinity are not valid JSON numbers."]
        if isinstance(value, (dict, list)):
            if depth > MAX_JSON_DEPTH:
                return [f"JSON is nested more than {MAX_JSON_DEPTH} levels deep."]
            items = value.items() if isinstance(value, dict) else enumerate(value)
            for k, v in items:
                stack.append(
                    (v, depth + 1, f"{where}.{k}" if where != "<root>" else str(k))
                )
    return []


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_feature_document(
    content: Any, use_case: Optional[str] = None, *, tenant: str
) -> FeatureFileValidation:
    """Check *content* against the extractor's own ``FeaturesFile`` model (the
    ``tenant``'s pack's spec model).

    Errors block an upload; warnings (duplicate ``feature_id``s, a ``use_case``
    field naming another file) are surfaced but do not.
    """
    FeaturesFile = _feature_files(tenant).spec_model()

    if not isinstance(content, dict):
        return FeatureFileValidation(
            valid=False, errors=["Top level must be a JSON object."]
        )
    shape = _shape_errors(content)
    if shape:
        return FeatureFileValidation(valid=False, errors=shape)
    try:
        parsed = FeaturesFile.model_validate(content)
    except ValidationError as exc:
        errors = []
        for err in exc.errors()[:_MAX_REPORTED_ERRORS]:
            loc = ".".join(str(p) for p in err.get("loc") or ()) or "<root>"
            errors.append(f"{loc}: {err.get('msg')}")
        return FeatureFileValidation(valid=False, errors=errors)

    warnings: List[str] = []
    if not parsed.features:
        warnings.append("File declares no features.")
    seen: set[str] = set()
    dupes: List[str] = []
    for feature in parsed.features:
        if feature.feature_id in seen and feature.feature_id not in dupes:
            dupes.append(feature.feature_id)
        seen.add(feature.feature_id)
    if dupes:
        warnings.append(f"Duplicate feature_id(s): {', '.join(dupes[:20])}")
    if (
        use_case
        and parsed.use_case
        and parsed.use_case.strip().lower() != use_case.strip().lower()
    ):
        warnings.append(
            f"File's use_case is '{parsed.use_case}' but it will be saved as "
            f"'{use_case}.json'."
        )
    return FeatureFileValidation(
        valid=True,
        feature_count=len(parsed.features),
        anchor_count=len(parsed.anchors),
        warnings=warnings,
    )


def _decode(tenant: str, body: bytes, use_case: str) -> Tuple[Any, Optional[str], Any]:
    """``(content, raw, validation)`` for stored bytes."""
    text = body.decode("utf-8", errors="replace")
    try:
        content = loads_strict(text)
    except ValueError as exc:
        return (
            None,
            text,
            FeatureFileValidation(valid=False, errors=[f"Not valid JSON: {exc}"]),
        )
    return content, None, validate_feature_document(content, use_case, tenant=tenant)


# ---------------------------------------------------------------------------
# S3 primitives (sync; called via asyncio.to_thread)
# ---------------------------------------------------------------------------


def _head(bucket: str, key: str) -> Optional[dict]:
    try:
        resp = browse_storage().head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if _is_not_found(exc):
            return None
        raise
    return resp


def _get(bucket: str, key: str) -> dict:
    try:
        resp = browse_storage().get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if _is_not_found(exc):
            raise FeatureFileNotFoundError(key) from exc
        raise
    return {
        "body": resp["Body"].read(),
        "size": resp.get("ContentLength"),
        "last_modified": _iso_z(resp.get("LastModified")),
        "etag": _clean_etag(resp.get("ETag")),
        "metadata": resp.get("Metadata") or {},
    }


def _list_backups(bucket: str, prefix: str) -> Tuple[List[dict], bool]:
    client = browse_storage()
    paginator = client.get_paginator("list_objects_v2")
    items: List[dict] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents") or []:
            key = obj.get("Key") or ""
            name = key[len(prefix) :]
            if not name or "/" in name:
                continue
            items.append(
                {
                    "name": name,
                    "size": obj.get("Size"),
                    "last_modified": _iso_z(obj.get("LastModified")),
                }
            )
    # Names embed a sortable UTC timestamp, so name order is time order.
    items.sort(key=lambda i: i["name"], reverse=True)
    truncated = len(items) > MAX_BACKUPS_LISTED
    return items[:MAX_BACKUPS_LISTED], truncated


def _info_from_head(
    use_case: str, sub_ta: Optional[str], product: str, head: Optional[dict]
) -> FeatureFileInfo:
    info = FeatureFileInfo(
        use_case=use_case,
        name=f"{use_case}.json",
        sub_ta=sub_ta,
        product_name=product or None,
        exists=head is not None,
    )
    if head is not None:
        info.size = head.get("ContentLength")
        info.last_modified = _iso_z(head.get("LastModified"))
        info.etag = _clean_etag(head.get("ETag"))
        info.uploaded_by = (head.get("Metadata") or {}).get(_UPLOADED_BY_META)
    return info


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class FeatureExtractService:
    """Logic only — no FastAPI types."""

    @staticmethod
    async def list_files(tenant: str) -> FeatureFileListing:
        use_cases = configured_use_cases(tenant)
        if not use_cases:
            return FeatureFileListing(files=[])
        locations = [_location(tenant, uc) for uc, _s, _p in use_cases]
        heads = await asyncio.gather(
            *(asyncio.to_thread(_head, b, k) for b, k in locations)
        )
        return FeatureFileListing(
            files=[
                _info_from_head(uc, sub_ta, product, head)
                for (uc, sub_ta, product), head in zip(use_cases, heads)
            ]
        )

    @staticmethod
    async def get_file(tenant: str, use_case: str) -> FeatureFileContent:
        uc, _sub_ta, _product = _resolve_use_case(tenant, use_case)
        bucket, key = _location(tenant, uc)
        obj = await asyncio.to_thread(_get, bucket, key)
        content, raw, validation = _decode(tenant, obj["body"], uc)
        return FeatureFileContent(
            use_case=uc,
            name=f"{uc}.json",
            size=obj["size"],
            last_modified=obj["last_modified"],
            etag=obj["etag"],
            uploaded_by=obj["metadata"].get(_UPLOADED_BY_META),
            content=content,
            raw=raw,
            validation=validation,
        )

    @staticmethod
    async def validate_file(
        tenant: str, use_case: str, content: Any
    ) -> FeatureFileValidation:
        uc, _sub_ta, _product = _resolve_use_case(tenant, use_case)
        return validate_feature_document(content, uc, tenant=tenant)

    @staticmethod
    async def upload_file(
        tenant: str,
        use_case: str,
        content: Any,
        *,
        uploaded_by: Optional[str] = None,
        expected_etag: Optional[str] = None,
    ) -> FeatureFileUploadResult:
        """Validate, back up the current object, then overwrite it."""
        uc, sub_ta, product = _resolve_use_case(tenant, use_case)
        bucket, key = _location(tenant, uc)

        validation = validate_feature_document(content, uc, tenant=tenant)
        if not validation.valid:
            raise InvalidFeatureFileError(validation)

        body = json.dumps(
            content, indent=2, ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        if len(body) > MAX_FILE_BYTES:
            raise FeatureFileTooLargeError(
                f"Feature file is {len(body)} bytes; the limit is {MAX_FILE_BYTES}."
            )

        current = await asyncio.to_thread(_head, bucket, key)
        if expected_etag is not None:
            current_etag = _clean_etag(current.get("ETag")) if current else None
            if current_etag != _clean_etag(expected_etag):
                raise StaleFeatureFileError(
                    f"{uc}.json changed since it was loaded; reload and retry."
                )

        stale = StaleFeatureFileError(
            f"{uc}.json changed while uploading; reload and retry."
        )
        backup: Optional[FeatureFileBackup] = None
        if current is not None:
            name = _backup_name(uc)
            backup_key = f"{_backup_prefix(key, uc)}{name}"
            try:
                await asyncio.to_thread(
                    browse_storage().copy_object,
                    Bucket=bucket,
                    Key=backup_key,
                    CopySource={"Bucket": bucket, "Key": key},
                    # Back up exactly the version this upload replaces.
                    CopySourceIfMatch=current["ETag"],
                )
            except ClientError as exc:
                if _is_conflict(exc):
                    raise stale from exc
                raise  # backup failed: never overwrite without one
            backup = FeatureFileBackup(
                name=name,
                size=current.get("ContentLength"),
                last_modified=_iso_z(current.get("LastModified")),
            )

        put_kwargs: dict[str, Any] = {
            "Bucket": bucket,
            "Key": key,
            "Body": body,
            "ContentType": "application/json",
        }
        # Overwrite only the version that was just backed up (or, for a first
        # upload, only if nothing has appeared since): closes the head->put race.
        if current is not None:
            put_kwargs["IfMatch"] = current["ETag"]
        else:
            put_kwargs["IfNoneMatch"] = "*"
        if uploaded_by:
            # S3 user metadata must be ASCII.
            put_kwargs["Metadata"] = {
                _UPLOADED_BY_META: uploaded_by.encode("ascii", "replace").decode()
            }
        try:
            await asyncio.to_thread(browse_storage().put_object, **put_kwargs)
        except ClientError as exc:
            if _is_conflict(exc):
                raise stale from exc
            raise

        _feature_files(tenant).invalidate_cache(uc)
        logger.info(
            "feature extract JSON replaced: use_case=%s by=%s backup=%s bytes=%d",
            uc,
            uploaded_by,
            backup.name if backup else None,
            len(body),
        )

        head = await asyncio.to_thread(_head, bucket, key)
        return FeatureFileUploadResult(
            file=_info_from_head(uc, sub_ta, product, head),
            backup=backup,
            validation=validation,
        )

    @staticmethod
    async def list_backups(tenant: str, use_case: str) -> FeatureFileBackupListing:
        uc, _sub_ta, _product = _resolve_use_case(tenant, use_case)
        bucket, key = _location(tenant, uc)
        items, truncated = await asyncio.to_thread(
            _list_backups, bucket, _backup_prefix(key, uc)
        )
        return FeatureFileBackupListing(
            use_case=uc,
            backups=[FeatureFileBackup(**i) for i in items],
            truncated=truncated,
        )

    @staticmethod
    async def get_backup(
        tenant: str, use_case: str, backup_name: str
    ) -> FeatureFileContent:
        uc, _sub_ta, _product = _resolve_use_case(tenant, use_case)
        if not backup_name or ".." in backup_name:
            raise InvalidBackupNameError("Invalid backup name.")
        if not _BACKUP_NAME_RE.fullmatch(backup_name):
            raise InvalidBackupNameError("Invalid backup name.")
        bucket, key = _location(tenant, uc)
        obj = await asyncio.to_thread(
            _get, bucket, f"{_backup_prefix(key, uc)}{backup_name}"
        )
        content, raw, validation = _decode(tenant, obj["body"], uc)
        return FeatureFileContent(
            use_case=uc,
            name=backup_name,
            size=obj["size"],
            last_modified=obj["last_modified"],
            etag=obj["etag"],
            uploaded_by=obj["metadata"].get(_UPLOADED_BY_META),
            content=content,
            raw=raw,
            validation=validation,
        )
