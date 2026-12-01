"""Legacy Darwin tool copy.

This module is retained for backward compatibility only. Active Gene workflow
code imports `libs.tenant_configs.gene.workflow_tools.tools.get_darwin_data`.
Do not update this file when changing tenant-specific Darwin behavior.
"""

import os
from pathlib import Path
from typing import Annotated, Any, Dict, List

import pandas as pd
from langchain_core.tools import InjectedToolArg, tool
from openai import OpenAI
from pydantic import BaseModel

from libs.logging.logging import get_logger
from libs.search.opensearch_client import opensearch_client
from libs.search.opensearch_crud import opensearch_crud
from libs.utils.s3_sync import fetch_if_changed

logger = get_logger(__name__)

ENVIRONMENT = os.environ.get("ENVIRONMENT")
PRODUCT_CODE = os.environ.get("PRODUCT_CODE")
TENANT_NAME = os.environ.get("TENANT_NAME")

# Constants
DARWIN_INDEX_NAME = f"{ENVIRONMENT}-{TENANT_NAME}-{PRODUCT_CODE}-darwin-documents-v1"


def _create_darwin_error_response(
    error_type: str, message: str, **extra_details
) -> dict:
    """
    Create a standardized error response for Darwin data operations.

    Args:
        error_type: Type of error for tool_details
        message: Error message for context
        **extra_details: Additional details to include in tool_details

    Returns:
        Standardized error response dictionary
    """
    return {
        "context": message,
        "extra_kwargs": {
            "tool_display_name": "Darwin Data Search",
            "tool_details": {"error": error_type, **extra_details},
        },
    }


def _create_darwin_success_response(
    search_data: List[Dict[str, Any]], start_source_id: int = 0
) -> dict:
    """
    Create a standardized success response for Darwin data operations.

    Args:
        search_data: List of search results from Darwin index
        start_source_id: Starting source ID for citation numbering

    Returns:
        Standardized success response dictionary
    """
    document_str = ""
    chosen_docs = []

    for i, result in enumerate(search_data):
        # Use start_source_id + i for source_id numbering
        source_id = start_source_id + i

        # Format content with citation tags
        content = result.get("text", "")
        if content:
            document_str += f"""<source_{source_id}>
<title>{result.get("title")}</title>
<file_name>{result.get("file_name")}</file_name>
{content}
</source_{source_id}>
"""
        # Create document metadata for chosen_docs
        doc_info = {
            "source_id": source_id,
            "doc_id": result.get("doc_id"),
            "title": result.get("title"),
            "display_name": result.get(
                "display_name", result.get("title", "Unknown Darwin Document")
            ),
            "document_name": result.get(
                "display_name", result.get("title", "Unknown Darwin Document")
            ),
            "file_name": result.get("file_name"),
            "page_number": result.get("page_number"),
            "score": result.get("score"),
            "org_mdm_id": result.get("org_mdm_id"),
            "indexed_at": result.get("indexed_at"),
            "is_internal": True,
        }
        chosen_docs.append(doc_info)

    logger.debug(
        f"[DARWIN-COUNTER] Returning {len(chosen_docs)} documents with source_ids starting from {start_source_id}"
    )

    # Remove field from chosen docs to reduce payload size
    keys_to_remove = [
        "score",
        "org_mdm_id",
        "indexed_at",
    ]
    for val in chosen_docs:
        for key in keys_to_remove:
            if key in val:
                val.pop(key, None)

    return {
        "context": document_str,
        "extra_kwargs": {
            "tool_display_name": "Documents",
            "tool_details": chosen_docs,
        },
    }


def _call_openai_with_structured_response(
    prompt: str, response_model: BaseModel, model: str = "gpt-5-nano"
) -> dict:
    """
    Make an OpenAI API call with structured response parsing.

    Args:
        prompt: The prompt to send to the model
        response_model: Pydantic model for structured response
        model: OpenAI model to use (default: gpt-5-nano)

    Returns:
        Parsed response as dictionary
    """
    client = OpenAI()
    response = client.responses.parse(
        model=model,
        input=prompt,
        text_format=response_model,
    )
    return response.output_parsed.model_dump()


def _get_previous_darwin_document_count(conversation_state: dict) -> int:
    """Get the total count of Darwin documents from previous get_darwin_data tool calls in this session"""
    document_count = 0

    for message in conversation_state.get("messages", []):
        try:
            # Check for ToolMessage instances with name "get_darwin_data"
            # Handle both direct attributes and dict-like access
            message_type = getattr(message, "type", None) or (
                message.get("type") if isinstance(message, dict) else None
            )
            message_name = getattr(message, "name", None) or (
                message.get("name") if isinstance(message, dict) else None
            )

            if message_type == "tool" and (
                message_name == "get_darwin_data"
                or message_name == "get_documents"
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
                            f"[DARWIN-COUNTER] Found {len(tool_details)} docs in message"
                        )

        except Exception as e:
            logger.warning(f"[DARWIN-COUNTER] Error processing message: {e}")
            continue

    logger.debug(
        f"[DARWIN-COUNTER] Found {document_count} documents from previous get_darwin_data calls"
    )
    return document_count


class MdmIdResponse(BaseModel):
    mdm_id: str | None


class SimilarTitleResponse(BaseModel):
    title: str | None


def get_most_similar_title_from_user_query(
    site_name: str, title_doc_pairs: List[Dict[str, str]]
) -> str | None:
    """
    Get the mdm_id from the site_name by matching against Darwin files.

    Args:
        site_name: Site name to match against Darwin files
        title_doc_pairs: List of dictionaries with title, doc_id, and org_mdm_id

    Returns:
        org_mdm_id of the matched site or None if no good match found
    """
    if not title_doc_pairs:
        logger.debug("No title-doc pairs provided for similarity matching")
        return None

    logger.debug(
        f"Processing {len(title_doc_pairs)} title-doc pairs for site_name: {site_name}"
    )

    darwin_df_str = "\n".join(
        [
            f"<document><title>{pair['title']}</title><org_mdm_id>{pair['org_mdm_id']}</org_mdm_id><doc_id>{pair['doc_id']}</doc_id></document>"
            for pair in title_doc_pairs
            if pair.get("title") and pair.get("org_mdm_id") and pair.get("doc_id")
        ]
    )

    prompt = f"""
You are a helpful assistant that can get the mdm_id from the site_name.

You will be given a site_name and a a list of darwin files.

Your task is to return the mdm_id corresponding to the site_name from the list of darwin files.

The Darwin files maybe at a parent level corporation of the corresponding site. So keep this in mind while matching the site_name to the darwin files.

If you are unable to find the mdm_id, return None.

<darwin_files>
{darwin_df_str}
</darwin_files>

<site_name>
{site_name}
</site_name>

Return the mdm_id corresponding to the site_name from the list of darwin files.
"""
    logger.debug(f"Prompt: {prompt}")
    client = OpenAI()

    response = client.responses.parse(
        model="gpt-5-nano",
        input=prompt,
        text_format=MdmIdResponse,
    )
    response = response.output_parsed.model_dump()

    logger.debug(f"Response: {response}")
    matched_records = []

    if response.get("mdm_id"):
        try:
            matched_mdm_id = int(response.get("mdm_id"))
            # Find matching records for this mdm_id
            for pair in title_doc_pairs:
                if pair.get("org_mdm_id") == matched_mdm_id:
                    matched_records.append(pair)

            logger.debug(f"Matched Records: {matched_records}")
            logger.debug(f"Returning matched_mdm_id: {matched_mdm_id}")
            return str(matched_mdm_id)
        except (ValueError, TypeError) as e:
            logger.error(
                f"Error converting mdm_id to int: {response.get('mdm_id')}, error: {e}"
            )
            return None
    else:
        logger.debug("No mdm_id found in response")
        return None


def get_mdm_id_by_site_code(site_code: str) -> List[str]:
    """
    Get MDM IDs for sites filtered by site code.

    Args:
        site_code: Site ecosystem code to filter by (e.g., "E40"). Required.
        top_n: Number of top matches to return. Default is 3.

    Returns:
        List of MDM IDs as strings
    """

    # Local Darwin mapping CSV path
    darwin_csv_path = Path("./data/darwin/mapping/darwin_mapping.csv")

    # Ensure directory exists
    darwin_csv_path.parent.mkdir(parents=True, exist_ok=True)

    # S3 sync configuration
    s3_bucket = os.getenv("AWS_S3_DATA_INGESTION_BUCKET")
    s3_key = "data/darwin/mapping/darwin_mapping.csv"

    # Sync from S3 if file doesn't exist locally or if S3 version is newer
    if s3_bucket:
        try:
            logger.debug(
                f"Syncing Darwin mapping data from S3: s3://{s3_bucket}/{s3_key}"
            )
            updated = fetch_if_changed(
                bucket=s3_bucket, key=s3_key, out_path=str(darwin_csv_path)
            )
            if updated:
                logger.info("Darwin mapping data updated from S3")
            else:
                logger.debug("Darwin mapping data is up to date")
        except FileNotFoundError:
            logger.warning(
                f"Darwin mapping file not found in S3: s3://{s3_bucket}/{s3_key}"
            )
        except Exception as e:
            logger.error(f"Error syncing Darwin mapping from S3: {e}")
    else:
        logger.warning("AWS_S3_DATA_INGESTION_BUCKET not configured, skipping S3 sync")

    # Check if file exists locally after sync attempt
    if not darwin_csv_path.exists():
        logger.error(
            f"Darwin mapping file not found locally and could not sync from S3: {darwin_csv_path}"
        )
        return []

    try:
        darwin_df = pd.read_csv(darwin_csv_path)
        logger.debug(f"Loaded Darwin data with {len(darwin_df)} records")

        # Step 1: Filter by site_code (required parameter)
        # Filter rows where site_ecosystem_code contains the site_code
        # Handle comma-separated values like "E39, E40"
        mask = (
            darwin_df["site_ecosystem_code"]
            .fillna("")
            .str.contains(site_code, case=False, na=False, regex=False)
        )
        darwin_df_filtered = darwin_df[mask]
        logger.debug(
            f"Filtered to {len(darwin_df_filtered)} records matching site_code: {site_code}"
        )

        if darwin_df_filtered.empty:
            logger.warning(f"No records found for site_code: {site_code}")
            return []

        # Extract all unique MDM IDs from filtered data
        mdm_ids = (
            darwin_df_filtered["org_mdm_id"].dropna().unique().astype(str).tolist()
        )

        logger.debug(f"Found {len(mdm_ids)} unique MDM IDs for site_code {site_code}")
        return mdm_ids

    except Exception as e:
        logger.error(f"Error loading Darwin data: {e}")
        return []


def generate_embeddings_for_user_query(user_query: str):
    # print(f"generating embeddings for user query {user_query}")
    try:
        openai_client = OpenAI()
        embedding_response = openai_client.embeddings.create(
            model="text-embedding-3-large", input=user_query
        )
        query_embedding = embedding_response.data[0].embedding
        logger.debug(f"Generated embedding for query: '{user_query}'")
        return query_embedding
    except Exception as e:
        logger.warning(
            f"Failed to generate embedding, falling back to text search: {e}"
        )


def search_darwin_index(
    org_mdm_id: str, user_query: str, size: int = 10
) -> List[Dict[str, Any]]:
    """
    Search Darwin index using semantic search (k-NN vector similarity).

    Args:
        org_mdm_id: Organization MDM ID to filter results
        user_query: User's search query to match against text field
        size: Number of results to return (default: 10)

    Returns:
        List of matching documents from Darwin index, ranked by cosine similarity
    """
    if not opensearch_client.is_available():
        logger.error("OpenSearch client is not available")
        return []

    client = opensearch_client.get_client()
    if not client:
        logger.error("Failed to get OpenSearch client")
        return []

    # print("Requesting to generate embeddings for user query")

    user_query_embedding = generate_embeddings_for_user_query(user_query)

    if not user_query_embedding:
        return []

    try:
        search_body = {
            "size": size,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": user_query_embedding,
                        "k": size,
                        "filter": {"term": {"org_mdm_id": org_mdm_id}},
                    }
                }
            },
            "_source": {"excludes": ["embedding"]},
        }

        # Execute search
        index_name = DARWIN_INDEX_NAME
        response = client.search(index=index_name, body=search_body)

        # Process results
        results = []
        hits = response.get("hits", {}).get("hits", [])

        logger.debug(
            f"Found {len(hits)} results for org_mdm_id: {org_mdm_id}, query: '{user_query}' (requested size: {size})"
        )

        for hit in hits:
            source = hit.get("_source", {})
            result = {
                "score": hit.get("_score", 0),
                "doc_id": source.get("doc_id"),
                "title": source.get("title"),
                "display_name": source.get("display_name"),
                "file_name": source.get("file_name"),
                "text": source.get("text"),
                "visual_description": source.get("visual_description"),
                "full_output": source.get("full_output"),
                "pdf_path": source.get("pdf_path"),
                "image_path": source.get("image_path"),
                "page_number": source.get("page_number"),
                "org_mdm_id": source.get("org_mdm_id"),
                "indexed_at": source.get("indexed_at"),
            }
            results.append(result)

        return results

    except Exception as e:
        logger.error(f"Error searching Darwin index: {e}")
        return []


darwin_tool_text_instructions = """

## Tool Purpose
You can use the get_darwin_data tool to retrieve comprehensive organizational intelligence about healthcare sites, hospitals, health systems, and clinics from Darwin reports. This includes leadership information, organizational structure, strategic initiatives, clinical programs, technology systems, payer relationships, and operational details.

This looks up Darwin Reports which are usually at the health system level to retrieve information.

## Tool Parameters
- **site_name** (required): Single site name - be as specific as possible with the full legal name
- **user_query** (required): Specific question about that organization

## Access & Validation
- The tool automatically validates that the TAM has access to that site based on their team_code/ecosystem
- Only sites within the TAM's authorized territory/accounts will return data

## Best Use Cases
Use this tool for questions about:
- **Leadership & Contacts**: Pharmacy directors, CMOs, P&T committee members, department heads, ACO contacts
- **Organizational Structure**: Corporate hierarchy, IDN membership, facility relationships, reporting structures
- **Technology Systems**: EMR/EHR platforms, pharmacy systems, data analytics tools
- **Strategic Initiatives**: Annual priorities, cost-containment programs, quality initiatives, transformation projects
- **Clinical Programs**: Specialty clinics, Centers of Excellence, infusion services, clinical trials, service lines
- **Payer & Financial**: Payer mix, ACO participation, value-based contracts, GPO relationships, 340B status
- **Operational Details**: Bed count, patient volume, staffing information, capacity constraints
- **Market Position**: Competitive landscape, market share, partnerships, M&A activity
- **Governance**: P&T committee structure, formulary processes, meeting frequencies, decision-making protocols

## Query Examples
Good user_query parameters include:
- "Who is the pharmacy director and what is their contact information?"
- "EMR/EHR system in use and any planned technology upgrades"
- "P&T committee members, meeting frequency, and formulary review process"
- "ACO participation and key contacts within the ACO"
- "Strategic initiatives and priorities for the current year"
- "Specialty pharmacy and infusion services structure and capacity"
- "Value-based payment models and contracts"
- "Organizational structure and IDN relationships"
- "Payer mix and top payer partnerships"
- "Clinical programs in [therapeutic area] and relevant contacts"

## Source Citation Requirements
- The tool returns information with proper source citations (e.g., [source_0], [source_1], [source_2])
- **ALWAYS reference the source numbers** provided in the tool output when presenting information
- Use attribution phrases like: "According to [source_0]...", "The Darwin report indicates [source_1]...", "As documented in [source_2]..."
- For inline citations, use square brackets format: [source_0], [source_1], [source_2]
- If information comes from multiple sources, cite all relevant sources

## Important Usage Guidelines
1. **Site Name Clarification**: Before calling this tool, obtain the full, official site name from the user when possible. If only a partial name is provided, ask for clarification to improve match accuracy.

2. **Exclusive Data Access**: This tool provides access to Darwin organizational documents and proprietary intelligence that other tools cannot access. Use it for any site-specific organizational questions.

3. **Single Site Focus**: This tool is optimized for single-site queries. For multi-site comparisons, make separate calls per site.

4. **Specificity**: Frame the user_query parameter as specifically as possible to get the most relevant information. Vague queries may return broader results.

5. **Source Transparency**: Always maintain transparency about where information comes from by citing Darwin sources. This builds trust and allows TAMs to verify details.

6. **Structured Responses**: When presenting Darwin data, organize information clearly with headers and bullet points for easy scanning by busy TAMs.

## Error Handling
- If a site is not found, suggest checking the spelling or asking the user for the full legal name
- If access is denied, inform the TAM that the site may not be in their authorized territory
- If information is not available in the Darwin report, clearly state what was searched for and what was not found
"""


@tool(description=darwin_tool_text_instructions)
def get_darwin_data(
    tam_user_id: Annotated[str, InjectedToolArg],
    site_name: str,
    user_query: str,
    top_n: Annotated[int, InjectedToolArg] = 20,
    conversation_state: Annotated[dict, InjectedToolArg] = None,
    start_source_id: Annotated[int, InjectedToolArg] = None,
):
    """
    Search Darwin organizational documents for detailed site information.

    First validates if user has access to that site, then performs vector search
    for the most relevant results.

    Args:
        site_name: Name of the site/organization to search
        user_query: Specific query about the organization

    Returns:
        Comprehensive organizational information from Darwin documents with citations
    """

    # Auto-calculate start_source_id based on previous document count
    logger.debug(
        f"[DARWIN-COUNTER] get_darwin_data called with start_source_id={start_source_id}, has_conversation_state={conversation_state is not None}"
    )

    if start_source_id is None and conversation_state is not None:
        try:
            start_source_id = _get_previous_darwin_document_count(conversation_state)
            logger.debug(
                f"[DARWIN-COUNTER] Auto-calculated start_source_id={start_source_id}"
            )
        except Exception as e:
            logger.error(f"[DARWIN-COUNTER] Error calculating previous doc count: {e}")
            start_source_id = 0
    elif start_source_id is None:
        start_source_id = 0
        logger.debug("[DARWIN-COUNTER] Using default start_source_id=0")
    # print("\n" + "=" * 60)
    # print("Requesting Darwin data:")
    # print("tam user_id:", tam_user_id)
    # print("site_name:", site_name)
    # print("user_query:", user_query)
    # print("\n" + "=" * 60)
    from libs.tenant_configs.gene.tam_seeder import (
        TenantUserSeeder,
    )  # lazy: avoids loading

    tam_seeder_data = TenantUserSeeder.get_instance()
    site_code = None
    if tam_seeder_data.tam_exists("gene", tam_user_id):
        tam_data = tam_seeder_data.get_tam_data("gene", tam_user_id)
        site_code = tam_data["team_code"]
    if not site_code:
        return _create_darwin_error_response(
            "No site code found",
            f"No site code found for TAM user {tam_user_id}. User does not have access to any ecosystem.",
            tam_user_id=tam_user_id,
        )
    mdm_ids = get_mdm_id_by_site_code(site_code)
    # print("mdm_ids", mdm_ids)
    if not len(mdm_ids):
        # print("No MDM IDs found for site code:", site_code)
        return _create_darwin_error_response(
            "No organization data found",
            f"No valid organization data found for site '{site_name}' in ecosystem {site_code}. Site may not be accessible to this user.",
            site_name=site_name,
            site_code=site_code,
        )
    get_titles_with_org_mdm_id = get_unique_darwin_document_titles(mdm_ids)
    # print("get_titles_with_org_mdm_id", get_titles_with_org_mdm_id)
    if not len(get_titles_with_org_mdm_id):
        # print("No titles found for site code:", site_code)
        return _create_darwin_error_response(
            "No organization data found",
            f"No valid organization data found for site '{site_name}' in ecosystem {site_code}. Site may not be accessible to this user.",
            site_name=site_name,
            site_code=site_code,
        )
    # Get the most relevant org_mdm_id based on site_name and titles
    org_mdm_id = get_most_similar_title_from_user_query(
        site_name, get_titles_with_org_mdm_id
    )
    # print("org_mdm_id", org_mdm_id)
    if not org_mdm_id:
        return _create_darwin_error_response(
            "No organization data found",
            f"No valid organization data found for site '{site_name}' in ecosystem {site_code}. Site may not be accessible to this user.",
            site_name=site_name,
            site_code=site_code,
        )
    # print(
    #     f"Searching Darwin organization documents: org_mdm_id={org_mdm_id}, user_query={user_query}"
    # )
    search_data = search_darwin_index(org_mdm_id, user_query, top_n)

    if search_data:
        return _create_darwin_success_response(search_data, start_source_id)
    else:
        return _create_darwin_error_response(
            "No search results found",
            f"No Darwin data found for '{site_name}' with query '{user_query}'",
            site_name=site_name,
            query=user_query,
            results_count=0,
        )


def get_unique_darwin_document_titles(
    org_mdm_ids: List[str] = None,
) -> List[Dict[str, str]]:
    """
    Get unique title-doc_id-org_mdm_id combinations from Darwin documents index.

    Args:
        org_mdm_ids: Optional list of org_mdm_ids to filter by

    Returns:
        List of dictionaries with title, doc_id, and org_mdm_id
    """
    try:
        title_doc_pairs = opensearch_crud.get_unique_darwin_titles(org_mdm_ids)
        logger.debug(
            f"Retrieved {len(title_doc_pairs)} unique Darwin document title-doc_id-org_mdm_id combinations"
        )
        return title_doc_pairs
    except Exception as e:
        logger.error(f"Error getting unique Darwin titles: {e}")
        return []
