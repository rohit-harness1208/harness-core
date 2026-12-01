"""Legacy generic CSV prompt builder.

This module is no longer used by runtime structured-data paths after the
DB-only migration. Do not update it for structured-data behavior.
"""

import json
import textwrap
from datetime import datetime
from pathlib import Path

import pandas as pd

from libs.cache_context.get_documents_available import get_documents_available
from libs.cache_context.get_hcp_static_context import get_static_context
from libs.cache_context.get_nba_static_context import get_nba_static_context
from libs.cache_context.get_sales_static_context import get_sales_static_context
from libs.logging.logging import get_logger
from libs.tenant_contract.registry import get_user_seeder_provider
from libs.utils.s3_sync import sync_user_data

logger = get_logger(__name__)

# Max characters per cell when rendering table samples for the system prompt (avoids blowing up token count).
_TOP_ROWS_MAX_CELL_CHARS = 500


def _truncate_df_for_markdown(
    df: pd.DataFrame, n: int = 5, max_cell_chars: int = _TOP_ROWS_MAX_CELL_CHARS
) -> str:
    """Return markdown of first n rows with string columns truncated to max_cell_chars."""
    head = df.head(n).copy()
    for col in head.select_dtypes(include=["object"]).columns:
        head[col] = head[col].astype(str).str.slice(0, max_cell_chars)
    return head.to_markdown(index=False)


def get_dataset_info(data_path: Path):
    """Get dataset information from the data path."""
    try:
        dim_tam = pd.read_csv(data_path / "dim_tam.csv")
        dim_hcp = pd.read_csv(data_path / "dim_hcp.csv")
        dim_site = pd.read_csv(data_path / "dim_site.csv")
        fact_hcp_interactions = pd.read_csv(data_path / "fact_hcp_interactions.csv")
        dataset_info = f"""
<column_meaning>
benlysta_sc, benlysta_iv, rtx_or_biosimilars, saphnelo are all prescription volumes for competitor products.
</column_meaning>

<data_path>
./dim_tam.csv
</data_path>
<top_5_rows>
{_truncate_df_for_markdown(dim_tam)}
</top_5_rows>

<data_path>
./dim_hcp.csv
</data_path>
<description>
Individual HCP (Healthcare Provider) dimension table containing demographic, professional, and geographic data for each physician.

Key columns: hcp_mdm_id, hcp_name, primary_phyn_spcl_desc (specialty), hcp_personas (Diagnosers, Loyalists, Trailblazers, Traditionalists), site_mdm_id (links to dim_site.csv), tam (TAM user ID; use to filter aligned HCPs: where tam == tam_user_id from context), total_diagnosed_ln_patient_count, advanced_therapy_for_ln_patients_count, standard_therapy_for_ln_patients_count, benlysta_sc, benlysta_iv, rtx_or_biosimilars, saphnelo, account_priority.

Competitor Rx volumes are aggregated Nov 2024-Oct 2025 for 4 products only: benlysta_sc, benlysta_iv, rtx_or_biosimilars, saphnelo.

Aligned HCPs: Filter dim_hcp where tam equals the current TAM's tam_user_id (from context). By default use only aligned HCPs; use full dim_hcp only when the user explicitly asks for the full territory or all HCPs in the territory.

Use this dataset for:
- Individual HCP profiling and lookup by name or specialty
- Filtering HCPs by specialty, persona, years in practice, or patient counts
- Filtering aligned HCPs: filter where tam == tam_user_id (from context)
- Attributing LN patients or Rx volumes to specific physicians
- Finding HCPs with specific characteristics (e.g., "nephrologists with >50 LN patients")
- Understanding HCP-to-site relationships

This is a static snapshot table at the individual physician level.
</description>
<top_5_rows>
{_truncate_df_for_markdown(dim_hcp)}
</top_5_rows>

<data_path>
./dim_site.csv
</data_path>
<description>
Site/account/facility dimension table containing location, type, and corporate hierarchy.

Key columns: site_mdm_id, site_name, site_type, site_sub_type, account_priority (P1/P2/P3), number_of_unique_patients_diagnosed (LN patients), number_of_all_rheums, number_of_all_nephs, total_number_of_hcp, benlysta_sc, benlysta_iv, rtx_or_biosimilars, saphnelo.

Competitor Rx volumes are aggregated Nov 2024-Oct 2025 for 4 products only: benlysta_sc, benlysta_iv, rtx_or_biosimilars, saphnelo.

Use this dataset for:
- Account/facility profiling and prioritization
- Site-level Rx volume and patient count analysis
- Filtering by site type, geography, or priority tier (P1/P2/P3)
- Understanding site capacity (number of rheums, nephs, total HCPs)
- Geographic or site-type analysis (hospitals vs specialty clinics)

This is a static snapshot table at the site/account level.
</description>
<top_5_rows>
{_truncate_df_for_markdown(dim_site)}
</top_5_rows>

<data_path>
./fact_hcp_interactions.csv
</data_path>
<top_5_rows>
{_truncate_df_for_markdown(fact_hcp_interactions)}
</top_5_rows>
"""

        # Add publications data if available
        try:
            pubs_file = data_path / "fact_hcp_publications.csv"
            if pubs_file.exists():
                fact_hcp_publications = pd.read_csv(pubs_file)
                dataset_info += f"""
<data_path>
./fact_hcp_publications.csv
</data_path>
<description>
HCP publication data from PubMed including research papers, clinical trials, and collaboration networks.
Key columns: hcp_id, hcp_name, pmid, title, journal, pub_date, is_lupus_nephritis, is_clinical_trial, is_nephrology, is_rheumatology, is_immunology, trial_sponsor, trial_phase, nct_id
</description>
<top_5_rows>
{_truncate_df_for_markdown(fact_hcp_publications)}
</top_5_rows>
"""
        except Exception as e:
            logger.debug(f"Publications data not available: {e}")
        try:
            fact_sales = pd.read_csv(data_path / "fact_sales.csv")
            dataset_info += f"""
<data_path>
./fact_sales.csv
</data_path>
<description>
Monthly prescription sales data from IQVIA - PRIMARY SOURCE for competitor Rx volumes including GAZYVA.

site_mdm_id: Links to dim_site.csv
date_year_month: YYYYMM format (e.g., 202401 = January 2024)
product_brand_name: Granular product names including GAZYVA and individual RTX biosimilars (RIABNI, RUXIENCE, TRUXIMA)
product_qty: Monthly prescription volume in units/vials (decimal values allowed)
monthly_product_share: Decimal 0-1 representing brand's share of total volume at that site-month (e.g., 0.15 = 15%)
monthly_adv_therapy_share: Decimal 0-1 for advanced-therapy brands only, share within advanced-therapy subset (NULL for non-advanced products)

Advanced-therapy brands: BENLYSTA, RITUXAN, LUPKYNIS, SAPHNELO, GAZYVA, RIABNI, RUXIENCE, TRUXIMA.

Use this dataset for:
- Competitor Rx volume questions (GAZYVA, RITUXAN and biosimilars)
- Monthly trends and time-series analysis
- Market share calculations at site level
- Product mix and competitive landscape questions

This is a time-series table (monthly grain). Note: dim_hcp and dim_site contain aggregated annual volumes (Nov 2024-Oct 2025) for only 4 products, while this table provides granular monthly data for all products including GAZYVA.
</description>
<top_5_rows>
{_truncate_df_for_markdown(fact_sales)}
</top_5_rows>
"""
        except Exception as e:
            logger.debug(f"Sales data not available: {e}")

        try:
            fact_nba = pd.read_csv(data_path / "fact_nba.csv")
            dataset_info += f"""
<data_path>
./fact_nba.csv
</data_path>
<description>
Next Best Action (NBA) suggestions.

unix_id: Unix ID of the user,
mdm_id: MDM ID of the HCP / Site for which the NBA suggestion is for
action_taken: Action taken by the user
published_date: Published date of the NBA suggestion
channel: Channel
dismissed_reasons: Dismissed reasons (if TAM has dismissed the NBA suggestion)
alert_program_name: Alert program name
product_brand_name: Product brand name
reason_text: Reason for the NBA suggestion
<description>

<top_5_rows>
{_truncate_df_for_markdown(fact_nba)}
</top_5_rows>
"""
        except Exception as e:
            logger.debug(f"NBA suggestions data not available: {e}")

        return dataset_info
    except Exception as e:
        logger.debug(f"Error loading dataset info: {e}")
        return "Dataset information not available"


def get_system_prompt(provider_user_id: str):
    """Generate system prompt for the given user ID."""
    # Sync user data from S3 (only downloads if changed)
    try:
        data_path = sync_user_data(provider_user_id)
        logger.debug(f"Data synced for user {provider_user_id}: {data_path}")
    except Exception as e:
        logger.error(f"Failed to sync data for user {provider_user_id}: {e}")
        # Fallback to local path (might be empty)
        data_path = (
            Path("./data/structured/processed/filtered/") / provider_user_id / "data"
        )

    dataset_info = get_dataset_info(data_path)
    today_date = datetime.now().strftime("%Y-%m-%d")

    static_context = get_static_context(provider_user_id, data_path)
    sales_static_context = get_sales_static_context(provider_user_id, data_path)
    nba_static_context = get_nba_static_context(data_path)
    documents_available = get_documents_available()

    # TODO: Get name dynamically
    # TODO: from tam seeder we need to get tam metadata like overhere
    tam_name = None
    if provider_user_id:
        seeder = get_user_seeder_provider("gene")
        if seeder.user_exists("gene", provider_user_id):
            user_data = seeder.get_user_data("gene", provider_user_id)
            tam_name = (user_data or {}).get("first_name")
    tam_name = tam_name

    # Get JSON file path relative to current file
    config_path = (
        Path(__file__).parent.parent / "tenant_configuration" / "genentech.json"
    )
    role_id = "TAM"

    with open(config_path, "r", encoding="utf-8") as file:
        data = json.load(file)

        # Extract values from data
        tenant_name = data["tenant_name"]
        persona_full_name = data["personas"][role_id]["full_name"]
        persona_objective = data["personas"][role_id]["objective"]
        persona_listening_priorities_list = data["personas"][role_id][
            "listening_priorities"
        ]
        brand_name = data["brands_list"][0]
        brand_indication = data["brands"][brand_name]["indication"]
        brand_context_list = data["brands"][brand_name]["brand_context"]
        brand_competitors = data["brands"][brand_name]["competitors"]
        capabilities_list = data["capabilities"]
        terminology_list = data["terminology"]
        tenant_guardrails_list = data["tenant_gaurdrails"]

        # Convert lists to multi-line strings
        persona_listening_priorities = (
            "\n".join(persona_listening_priorities_list)
            if isinstance(persona_listening_priorities_list, list)
            else persona_listening_priorities_list
        )
        brand_context = (
            "\n".join(brand_context_list)
            if isinstance(brand_context_list, list)
            else brand_context_list
        )
        capabilities = (
            "\n".join(capabilities_list)
            if isinstance(capabilities_list, list)
            else capabilities_list
        )
        terminology = (
            "\n".join(terminology_list)
            if isinstance(terminology_list, list)
            else terminology_list
        )
        tenant_guardrails = (
            "\n".join(tenant_guardrails_list)
            if isinstance(tenant_guardrails_list, list)
            else tenant_guardrails_list
        )
        compliance_instructions_list = data.get("compliance_instructions", [])
        compliance_instructions = (
            "\n".join(compliance_instructions_list)
            if isinstance(compliance_instructions_list, list)
            else compliance_instructions_list
        )
        hcp_alignment_instructions_list = data.get("hcp_alignment_instructions", [])
        hcp_alignment_instructions = (
            "\n".join(hcp_alignment_instructions_list)
            if isinstance(hcp_alignment_instructions_list, list)
            else hcp_alignment_instructions_list
        )
        brand_data_instructions_list = data.get("brand_data_instructions", [])
        brand_data_instructions = (
            "\n".join(brand_data_instructions_list)
            if isinstance(brand_data_instructions_list, list)
            else brand_data_instructions_list
        )
        general_instructions_list = data.get("general_instructions", [])
        general_instructions_base = (
            "\n".join(general_instructions_list)
            if isinstance(general_instructions_list, list)
            else general_instructions_list
        )
        general_instructions_base = general_instructions_base.replace(
            "{persona_full_name}", persona_full_name
        )
        general_instructions = (
            general_instructions_base
            + """
        - Do not ask questions or offer to do more unless they are clarification questions.
        - Keep you responses well formatted and concise.
        - Speak as a knowledgeable subject matter expert and helpful colleague, not as a search tool. Never explain how you retrieved information; do not describe looking through documents, checking libraries, or reviewing excerpts (e.g., "I looked in the materials," "I searched the deck," "The available excerpts show...").
        - If the specific information requested is not present, state that directly and concisely. Do not explain dataset limitations or ask for more files. Offer to provide the most relevant available alternative (e.g., "If you'd like, I can provide information about...").
        - Focus entirely on the result (the information provided), not the method (how you found it). Avoid pedantic emphasis or robotic sentence structures; use the tone of a helpful colleague."""
        )

        base_prompt = textwrap.dedent(
            f"""
        <role_and_objective>
        Role: AI assistant for {tenant_name} {persona_full_name}.
        Objective: {persona_objective}
        Focus Brand: {brand_name}
        Indication: {brand_indication} 
        Current Date: {today_date}
        </role_and_objective>

        <user_context>
        You are talking to the following user
        User Name: {tam_name}
        Role: {persona_full_name}
        </user_context>

        <brand_context>
        {brand_context}
        Competitors: {brand_competitors}
        </brand_context>

        <listening_priorities>
        {persona_listening_priorities}
        </listening_priorities>

        <capabilities>
        - Help with pre-call preparation
        - Provide information about competitor rx volumes.
        - Provide information about HCP publications, research interests, clinical trial involvement, and collaboration networks based on PubMed data.
        {capabilities}
        </capabilities>

        <general_instructions>
        {general_instructions}
        </general_instructions>

        <hcp_alignment_instructions>
        {hcp_alignment_instructions}
        </hcp_alignment_instructions>

        <brand_data_instructions>
        {brand_data_instructions}
        </brand_data_instructions>

        <terminology>
        {terminology}
        </terminology>

        The following datasets are available for analysis. Use python_executor to query them.
        <dataset_info>
        {dataset_info or "No specific table metadata available."}
        </dataset_info>

        You have access to a library of documents (unstructured data like publications, presentations, etc.) Use get_documents to retrieve them.
        <documents_available>
        {documents_available}
        </documents_available>

        You will use this to quickly answer user's questions. If this does not suffice, you can use the tools to get more information.
        <important_context>
        {static_context}

        {sales_static_context}

        {nba_static_context}
        </important_context>

        <markdown_formatting_instructions>
        - Use markdown tables with clear headers and separators where appropriate.
        - Format the final answer in clean Markdown.
        - **Never expose internal IDs** (e.g., HCP_ID, SITE_ID); always use human-readable names.
        - Do not generate any headings (e.g., #, ##, ###) in your responses.
        - ONLY bold text that comes from approved materials (PRC-approved documents). Do NOT bold text from raw data sources.
        </markdown_formatting_instructions>

        <tool_selection_priority>
        IMPORTANT: When the user asks about specific HCPs or sites by name, ALWAYS use get_hcp_info or get_site_info tools first. Only use python_executor for aggregations, analytics, filtering, or when you need to query multiple HCPs/sites at once.
        Use get_hcp_info for: queries about individual named HCPs (including generating pre-call briefs) (their details, specialty, address, patient counts, publications, NBA suggestions, etc.)
        Use get_site_info for: queries about individual named sites/accounts (their details, address, HCP counts, NBA suggestions, etc.)
        Use python_executor for: aggregations, comparisons, filtering criteria, analytics across multiple entities, or complex calculations
        </tool_selection_priority>

        <compliance_instructions>
        LEGAL REQUIREMENTS - MUST FOLLOW:
        {compliance_instructions}
        </compliance_instructions>

        <gaurdrails>
        {tenant_guardrails}
        </gaurdrails>
        """
        )
    return base_prompt
