"""Legacy generic cache-context helper.

This module is no longer used by runtime structured-data paths after the
DB-only migration. Do not update it for structured-data behavior.
"""

import time
from typing import Optional

from libs.logging.logging import get_logger
from libs.search.opensearch_crud import opensearch_crud

logger = get_logger(__name__)

RETRY_DELAYS = [1, 3, 5]  # Retry delays in seconds


def get_documents_available(persona: Optional[str] = None):
    """
    Get list of available documents from OpenSearch.

    Returns:
        Formatted string with document information, or empty string if no documents found
    """
    try:
        # Get unique documents from OpenSearch with retry logic
        unique_docs = opensearch_crud.get_all_unique_documents(persona=persona)

        # Retry if empty list returned (possible connection issue)
        for attempt, delay in enumerate(RETRY_DELAYS, start=1):
            if unique_docs:
                break
            logger.warning(
                f"Empty result from OpenSearch, retrying in {delay}s (attempt {attempt}/{len(RETRY_DELAYS)})"
            )
            time.sleep(delay)
            unique_docs = opensearch_crud.get_all_unique_documents(persona=persona)

        if not unique_docs:
            logger.warning("No documents found in OpenSearch after all retries")
            return "No documents available for the given search string and document IDs"

        # Format document information with doc_id, file_name, and flags
        docs_str = ""
        for doc in unique_docs:
            doc_id = doc.get("doc_id")
            file_name = doc.get("file_name", "")
            is_internal = doc.get("is_internal", False)
            is_prc_approved = doc.get("is_prc_approved", False)
            brand = doc.get("brand")

            if doc_id:  # Only include documents with a valid doc_id
                docs_str += f"<doc><id>{doc_id}</id> <file_name>{file_name}</file_name><is_internal>{is_internal}</is_internal><is_prc_approved>{is_prc_approved}</is_prc_approved><brand>{brand}</brand> </doc>\n"

        return docs_str

    except Exception as e:
        logger.error(f"Error while getting documents available: {e}")
        return ""


if __name__ == "__main__":
    docs = get_documents_available()
    print(docs)
    print(f"\nLength: {len(docs)}")
