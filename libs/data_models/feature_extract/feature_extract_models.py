"""Pydantic models for the admin Feature Extract (JSON) management surface.

Like the storage-browser models, nothing here echoes a bucket or an absolute
key: the client addresses a feature file by its ``use_case`` and a backup by
its file name. Additive fields are ``Optional[...] = None`` per house
convention.
"""

from typing import Any, List, Optional

from pydantic import BaseModel


class FeatureFileInfo(BaseModel):
    """One configured use_case and the state of its JSON in S3."""

    use_case: str
    name: str  # e.g. "bladder.json"
    sub_ta: Optional[str] = None
    product_name: Optional[str] = None
    exists: bool = False
    size: Optional[int] = None
    last_modified: Optional[str] = None
    etag: Optional[str] = None
    uploaded_by: Optional[str] = None


class FeatureFileListing(BaseModel):
    files: List[FeatureFileInfo] = []


class FeatureFileValidation(BaseModel):
    """Result of checking a JSON body against the extractor's ``FeaturesFile``
    schema — the exact model ``load_features`` validates on every load."""

    valid: bool
    feature_count: Optional[int] = None
    anchor_count: Optional[int] = None
    errors: List[str] = []
    warnings: List[str] = []


class FeatureFileContent(BaseModel):
    """The current (or a backup) JSON. ``content`` is the parsed document;
    when the stored bytes are not JSON at all it is ``None`` and ``raw``
    carries the text instead, so a broken file can still be inspected."""

    use_case: str
    name: str
    size: Optional[int] = None
    last_modified: Optional[str] = None
    etag: Optional[str] = None
    uploaded_by: Optional[str] = None
    content: Optional[Any] = None
    raw: Optional[str] = None
    validation: FeatureFileValidation


class FeatureFileUploadRequest(BaseModel):
    """Replacement JSON for one use_case.

    ``expected_etag`` is the ETag the client last read. When sent and the
    stored object has changed since, the upload answers 409 instead of
    silently overwriting someone else's edit.
    """

    content: Any
    expected_etag: Optional[str] = None


class FeatureFileBackup(BaseModel):
    name: str
    size: Optional[int] = None
    last_modified: Optional[str] = None


class FeatureFileBackupListing(BaseModel):
    use_case: str
    backups: List[FeatureFileBackup] = []
    truncated: bool = False


class FeatureFileUploadResult(BaseModel):
    file: FeatureFileInfo
    backup: Optional[FeatureFileBackup] = None
    validation: FeatureFileValidation
