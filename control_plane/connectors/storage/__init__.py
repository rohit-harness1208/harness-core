"""Storage and document retrieval plugs (S3, document management).

One vendor each, so no base class or registry entry.
"""

from control_plane.connectors.storage.documents import DocumentChunk, DocumentRetrieval
from control_plane.connectors.storage.s3 import S3Storage

__all__ = ["DocumentChunk", "DocumentRetrieval", "S3Storage"]
