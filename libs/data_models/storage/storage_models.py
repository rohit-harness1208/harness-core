"""Pydantic response models for the generic admin storage browser.

Feature-agnostic on purpose: no CRM types, no CRM strings. Every additive
field is ``Optional[...] = None`` per house convention, so a client written
against today's shape keeps working when a field is added.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel


class StorageEntry(BaseModel):
    """One row in a listing. ``type`` comes from the S3 response
    (``CommonPrefixes`` vs ``Contents``), never from the name's shape."""

    type: Literal["folder", "file"]
    name: str
    path: str  # relative to the scope's base prefix; folders end with "/"
    size: Optional[int] = None
    last_modified: Optional[str] = None


class StorageListing(BaseModel):
    """One level of one scope. Cursor-paginated: ``list_objects_v2`` returns no
    total and no random access, so a page/limit envelope would be fabricated."""

    scope: str
    path: str
    parent_path: Optional[str] = None
    entries: List[StorageEntry] = []
    has_more: bool = False
    next_cursor: Optional[str] = None


class StorageObject(BaseModel):
    """One presigned GET plus the object's own metadata. Deliberately echoes
    neither the bucket nor the composed key — the client has no use for
    either."""

    scope: str
    path: str
    name: str
    size: Optional[int] = None
    content_type: Optional[str] = None
    last_modified: Optional[str] = None
    url: str
    expires_in_seconds: int
    expires_at: str
