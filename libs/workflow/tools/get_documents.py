from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool

from libs.logging.logging import get_logger
from libs.workflow.tools.get_document_data_refresh_log import (
    get_document_data_refresh_log,
)

logger = get_logger(__name__)


import sentry_sdk  # noqa: E402
from openai import OpenAI  # noqa: E402

from libs.doc_mgmt_sdk.client import get_doc_mgmt_client, use_doc_mgmt  # noqa: E402
from libs.search.opensearch_crud import opensearch_crud  # noqa: E402

client = OpenAI()


def _get_previous_document_count(conversation_state: dict) -> int:
    """Get the total count of documents from previous get_documents tool calls in this session"""
    document_count = 0

    for message in conversation_state.get("messages", []):
        try:
            # Check for ToolMessage instances with name "get_documents"
            # Handle both direct attributes and dict-like access
            message_type = getattr(message, "type", None) or (
                message.get("type") if isinstance(message, dict) else None
            )
            message_name = getattr(message, "name", None) or (
                message.get("name") if isinstance(message, dict) else None
            )

            if message_type == "tool" and (
                message_name == "get_documents"
                or message_name == "get_darwin_data"
                or message_name == "get_ivis_data"
            ):
                # Try to get additional_kwargs
                additional_kwargs = getattr(message, "additional_kwargs", None) or (
                    message.get("additional_kwargs")
                    if isinstance(message, dict)
                    else None
                )

                if additional_kwargs and "tool_details" in additional_kwargs:
                    tool_details = additional_kwargs["tool_details"]
                    if isinstance(tool_details, list):
                        document_count += len(tool_details)
                        logger.debug(
                            f"[DOC-COUNTER] Found {len(tool_details)} docs in message"
                        )

        except Exception as e:
            logger.warning(f"[DOC-COUNTER] Error processing message: {e}")
            continue

    logger.debug(
        f"[DOC-COUNTER] Found {document_count} documents from previous get_documents calls"
    )
    return document_count


get_documents_tool_description = """- Use the get_documents tool to retrieve documents (unstructured data like publications, presentations, internal materials, brand guidelines etc.) that are most relevant to the user's query.
    - This tool accepts a query and optionally a list of document IDs and returns the most relevant content from the documents.
    - You will add inline citations to the final answer using the following format: [source_x].
    - If there are multiple source documents, you will add multiple citations to the final answer in the following format: [source_x][source_y]
    - You have to provide citations for all the information you provide in your answer.
    - Format your response in markdown.
    - Follow the markdown_formatting_instructions."""


@tool(description=get_documents_tool_description)
async def get_documents(
    query: str,
    doc_ids: list[str] = [],
    conversation_state: Annotated[dict, InjectedToolArg] = None,
    start_source_id: Annotated[int, InjectedToolArg] = None,
    persona: Annotated[str, InjectedToolArg] = None,
):
    """Get the documents and its content that are most relevant to the query

    Args:
        query: The search query. Should be a single question.
        doc_ids: List of document IDs to restrict the search to. If empty, all documents are searched.
    """
    # Get refresh log data for the document IDs
    refresh_logs = get_document_data_refresh_log(doc_ids) if doc_ids else {}
    logger.debug(f"Retrieved refresh logs for {len(refresh_logs)} datasets")

    # Auto-calculate start_source_id based on previous document count
    logger.debug(
        f"[DOC-COUNTER] get_documents called with start_source_id={start_source_id}, has_conversation_state={conversation_state is not None}"
    )

    if start_source_id is None and conversation_state is not None:
        try:
            start_source_id = _get_previous_document_count(conversation_state)
            logger.debug(
                f"[DOC-COUNTER] Auto-calculated start_source_id={start_source_id}"
            )
        except Exception as e:
            logger.error(f"[DOC-COUNTER] Error calculating previous doc count: {e}")
            start_source_id = 0
    elif start_source_id is None:
        start_source_id = 0
        logger.debug("[DOC-COUNTER] Using default start_source_id=0")

    logger.debug(
        f"Getting documents for query: '{query}' with start_source_id={start_source_id}"
    )

    query = query.strip()

    with sentry_sdk.start_span(op="tool", name="get_documents") as span:
        span.set_data("query", query)
        span.set_data("doc_ids_count", len(doc_ids))
        if persona:
            span.set_data("persona", persona)

        try:
            if use_doc_mgmt():
                if doc_ids:
                    logger.warning(
                        "get_documents: doc_ids filtering is not supported by the acme "
                        "retrieval API and will be ignored. doc_ids=%s",
                        doc_ids,
                    )
                results = await get_doc_mgmt_client().query(
                    query=query, persona=persona
                )
                if not results:
                    logger.warning("No documents found")
                    return {
                        "context": "No relevant documents were found for this query.",
                        "extra_kwargs": {
                            "tool_display_name": "Documents",
                            "tool_details": [],
                        },
                    }
                logger.debug(
                    f"Found {len(results)} documents from acme retrieval API"
                )
                search_results = [
                    {
                        "doc_id": str(r["document_id"]),
                        "title": r.get("document_name") or "Untitled",
                        "display_name": r.get("document_name") or "Untitled",
                        "file_name": r.get("document_name") or "Unknown",
                        "text": r.get("text") or "",
                        "page_number": r.get("page_number"),
                        "score": r.get("score"),
                        # Match the legacy OpenSearch/tenant paths so tool_details
                        # carries the internal/external flag consistently. Consumes
                        # the is_internal field newly added to the doc-mgmt
                        # retrieval API response.
                        "is_internal": r.get("is_internal"),
                    }
                    for r in results
                ]
            else:
                logger.debug(f"Generating embedding for query: '{query}'")
                question_embedding = client.embeddings.create(
                    input=query, model="text-embedding-3-large"
                )
                query_embedding = question_embedding.data[0].embedding
                logger.debug(
                    f"Searching OpenSearch with k-NN for {7} documents"
                    + (f" filtered by {len(doc_ids)} doc_ids" if doc_ids else "")
                )
                search_results = opensearch_crud.search_unstructured_documents(
                    query_text=query,
                    query_embedding=query_embedding,
                    doc_ids=doc_ids if doc_ids else None,
                    size=7,
                    persona=persona,
                )
                if not search_results:
                    logger.warning("No documents found in OpenSearch")
                    return {
                        "context": "No relevant documents were found for this query.",
                        "extra_kwargs": {
                            "tool_display_name": "Documents",
                            "tool_details": [],
                        },
                    }
                logger.debug(f"Found {len(search_results)} documents from OpenSearch")

        except Exception as e:
            logger.error(f"Error fetching documents: {e}")
            return {
                "context": "No relevant documents were found for this query.",
                "extra_kwargs": {
                    "tool_display_name": "Documents",
                    "tool_details": [],
                },
            }

        document_str = ""
        chosen_docs = []
        for i, document in enumerate(search_results):
            # Use start_source_id + i for source_id numbering
            source_id = start_source_id + i

            # Extract fields with safe defaults to avoid "None" strings in output
            title = document.get("title") or "Untitled"
            file_name = document.get("file_name") or "Unknown"
            text = document.get("text") or ""

            document_str += f"""<source_{source_id}>
<title>{title}</title>
<file_name>{file_name}</file_name>
{text}
</source_{source_id}>
"""

            # Create a copy to avoid modifying the original
            doc_copy = document.copy()
            doc_copy["source_id"] = source_id

            # Ensure page_number is an integer with default -1
            page_number = document.get("page_number")
            doc_copy["page_number"] = (
                int(page_number) if page_number is not None else -1
            )

            # Add display_name from the document data (fallback to title if not present)
            doc_copy["display_name"] = document.get("display_name") or title

            # Add refresh log data if available for this doc_id
            doc_id = document.get("doc_id")
            if doc_id and doc_id in refresh_logs:
                doc_copy["refresh_log"] = refresh_logs[doc_id]
                logger.debug(f"Added refresh log for doc_id {doc_id}")

            chosen_docs.append(doc_copy)

        # Remove fields from chosen docs to reduce payload size
        # Note: Keep 'score' for relevance tracking
        keys_to_remove = [
            "pdf_path",
            "image_path",
            "visual_description",
            "text",
            "full_output",
            "embedding",
            "indexed_at",
        ]
        for val in chosen_docs:
            for key in keys_to_remove:
                if key in val:
                    val.pop(key, None)

        return_value = {
            "context": document_str,
            "extra_kwargs": {
                "tool_display_name": "Documents",
                "tool_details": chosen_docs,
                # "chosen_docs": chosen_docs,  # Add for tracking in conversation state
            },
        }

        span.set_data("results_count", len(chosen_docs))
        logger.debug(
            f"[DOC-COUNTER] Returning {len(chosen_docs)} documents with source_ids starting from {start_source_id}"
        )
        return return_value
