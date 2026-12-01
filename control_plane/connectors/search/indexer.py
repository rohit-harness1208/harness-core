"""
Shared OpenSearch indexing helper used by WorkflowProvider implementations.

Copied from ``libs/workflow/helpers/search_indexer.py``. Changes: OpenSearch is
reached through ``connectors.search`` (the recorded copy of
``libs.search``); the "stubbed in this image" guards are kept as they were.
"""

import re
from datetime import datetime, timezone
from typing import Dict, List, Tuple

from libs.commons.utils.convert_floats_to_decimal import convert_decimals_to_float
from libs.logging.logging import get_logger

from control_plane.connectors.search import get_search, is_opensearch_enabled

logger = get_logger(__name__)


def index_session_for_search(
    user_id: str,
    session_id: str,
    session_data: Dict,
    all_messages: List[Dict],
    session_summary: str,
    tam_name: str,
) -> None:
    """Index session data into OpenSearch (no-op when OpenSearch is disabled)."""
    # `is_opensearch_enabled` is None (not a function) when the tenant image
    # ships libs.search as a stub — the stub module's __getattr__ returns None
    # for every name, so the import above succeeds but binds None. Check it the
    # same way `opensearch_crud is None` already guards the stubbed CRUD object;
    # calling it blind raises "'NoneType' object is not callable".
    if not callable(is_opensearch_enabled) or get_search is None:
        logger.debug(
            f"OpenSearch not available in this image, skipping search indexing "
            f"for session {session_id}"
        )
        return

    if not is_opensearch_enabled():
        logger.debug(
            f"OpenSearch not configured, skipping search indexing for session {session_id}"
        )
        return

    try:
        provider_user_id = session_data.get("providerUserId", "")
        session_type = session_data.get("sessionType", "unknown")
        session_title = session_data.get(
            "sessionTitle", f"{session_type.title()} Session"
        )
        created_at = convert_decimals_to_float(session_data.get("createdAt", 0)) or 0
        updated_at = convert_decimals_to_float(session_data.get("updatedAt", 0)) or 0

        session_created_date = datetime.fromtimestamp(
            created_at / 1000, tz=timezone.utc
        )
        session_updated_date = datetime.fromtimestamp(
            updated_at / 1000, tz=timezone.utc
        )

        conversation_content = _extract_conversation_text(all_messages)
        hcp_names, document_names = _extract_entities_from_messages(all_messages)

        success = get_search().index_session_data(
            user_id=user_id,
            session_id=session_id,
            tam_user_id=provider_user_id,
            tam_name=tam_name,
            session_type=session_type,
            session_title=session_title,
            session_created_date=session_created_date,
            session_updated_date=session_updated_date,
            conversation_content=conversation_content,
            session_summary=session_summary,
            hcp_names=hcp_names,
            document_names=document_names,
        )

        if success:
            logger.debug(
                f"Successfully indexed session {session_id} for search",
                extra={
                    "session_id": session_id,
                    "tam_user_id": provider_user_id,
                    "session_type": session_type,
                    "content_length": len(conversation_content),
                    "hcp_count": len(hcp_names),
                    "document_count": len(document_names),
                },
            )
        else:
            logger.warning(f"Failed to index session {session_id} for search")

    except Exception as e:
        logger.error(
            f"Error indexing session {session_id} for search: {e}",
            extra={"session_id": session_id, "error": str(e)},
        )
        # Don't raise — indexing failure shouldn't break the main flow


def _extract_conversation_text(all_messages: List[Dict]) -> str:
    """Extract conversation text from all messages for search indexing."""
    conversation_parts = []
    for message in all_messages:
        if not isinstance(message, dict):
            continue
        message_type = message.get("type")
        data = message.get("data", {})
        content = data.get("content", "")
        if message_type == "human" and content:
            conversation_parts.append(f"User: {content}")
        elif message_type == "ai" and content:
            if isinstance(content, list):
                text_parts = [
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                if text_parts:
                    conversation_parts.append(f"Assistant: {' '.join(text_parts)}")
            elif isinstance(content, str):
                conversation_parts.append(f"Assistant: {content}")
    return "\n".join(conversation_parts)


def _extract_entities_from_messages(
    all_messages: List[Dict],
) -> Tuple[List[str], List[str]]:
    """Extract HCP names and document names from messages."""
    hcp_names: set = set()
    document_names: set = set()

    for message in all_messages:
        if not isinstance(message, dict):
            continue
        message_type = message.get("type")
        data = message.get("data", {})

        if message_type == "tool":
            tool_name = data.get("name", "")
            content = data.get("content", "")
            if "hcp" in tool_name.lower() and content and isinstance(content, str):
                try:
                    hcp_names.update(
                        re.findall(r"Dr\.\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", content)
                    )
                    hcp_names.update(
                        re.findall(
                            r'"(?:name|full_name|hcp_name)"\s*:\s*"([^"]+)"',
                            content,
                            re.IGNORECASE,
                        )
                    )
                except Exception:
                    pass
            elif (
                "document" in tool_name.lower() and content and isinstance(content, str)
            ):
                try:
                    document_names.update(
                        re.findall(
                            r'"(?:title|name|document_name)"\s*:\s*"([^"]+)"',
                            content,
                            re.IGNORECASE,
                        )
                    )
                except Exception:
                    pass

        elif message_type == "ai":
            content = data.get("content", "")
            if content:
                try:
                    content_text = (
                        " ".join(
                            item.get("text", "")
                            for item in content
                            if isinstance(item, dict) and item.get("type") == "text"
                        )
                        if isinstance(content, list)
                        else str(content)
                    )
                    hcp_names.update(
                        re.findall(
                            r"Dr\.\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", content_text
                        )
                    )
                except Exception:
                    pass

    return list(hcp_names), list(document_names)
