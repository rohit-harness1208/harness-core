# UNUSED: no callers on dev as of 2026-11-03; copied by the copy rule, review after
# the refactor. Copied from libs/workflow/tools/get_site_info.py.
"""Legacy generic CSV tool.

This module is no longer used by runtime structured-data paths after the
DB-only migration. Do not update it for structured-data behavior.
"""

from typing import Annotated, List, Optional

import pandas as pd
from langchain_core.tools import InjectedToolArg, tool
from libs.logging.logging import get_logger
from libs.utils.s3_sync import sync_user_data
from pydantic import BaseModel
from rapidfuzz import fuzz, process

logger = get_logger(__name__)

# Actemra-related site columns from dim_site (required_columns.py). When present in CSV, surfaced in a dedicated block.
ACTEMRA_SITE_COLUMNS = [
    "actemra_target_flag",
    "actemra_iv_sc_sales_2h25",
    "actemra_iv_sales_2h25",
    "actemra_sc_sales_2h25",
    "actemra_iv_ms_q4_25",
    "actemra_sc_ms_q4_25",
]


class SiteInfo(BaseModel):
    name: str


def fuzzy_match_site_names(
    site_names: List[str], dim_site: pd.DataFrame, top_n: int = 3
) -> List[str]:
    """
    Match site names against the dim_site dataframe and return matching MDM IDs.
    First checks for exact substring matches (case-insensitive), then falls back to fuzzy matching.
    Returns top N matches for each input name.

    Args:
        site_names: List of site names to match
        dim_site: DataFrame containing site data with 'site_name' and 'site_mdm_id' columns
        top_n: Number of top matches to return for each name. Default is 3.

    Returns:
        List of matched site MDM IDs as strings
    """
    matched_mdm_ids = []

    # Create a lowercase version for matching while keeping original for reference
    dim_site_clean = dim_site.dropna(subset=["site_name"]).copy()
    dim_site_clean["site_name_lower"] = dim_site_clean["site_name"].str.lower()

    for name in site_names:
        # Convert input name to lowercase for matching
        name_lower = name.lower().strip()

        # First, try exact substring matching
        exact_matches = dim_site_clean[
            dim_site_clean["site_name_lower"].str.contains(
                name_lower, regex=False, na=False
            )
        ]

        if not exact_matches.empty:
            # Found exact matches, use up to top_n of them
            logger.info(f"Found {len(exact_matches)} exact matches for '{name}':")
            for idx, row in exact_matches.head(top_n).iterrows():
                original_name = row["site_name"]
                mdm_id = str(int(row["site_mdm_id"]))
                logger.info(f"Exact match: {original_name} (MDM ID: {mdm_id})")
                matched_mdm_ids.append(mdm_id)
        else:
            # No exact matches, fall back to fuzzy matching
            logger.info(f"No exact matches for '{name}', using fuzzy matching")
            all_site_names_lower = dim_site_clean["site_name_lower"].tolist()

            results = process.extract(
                name_lower, all_site_names_lower, scorer=fuzz.ratio, limit=top_n
            )

            if results:
                logger.info(f"Found {len(results)} fuzzy matches for '{name}':")
                for matched_name_lower, score, matched_index in results:
                    # Get the original name and MDM ID using the matched index
                    matched_row = dim_site_clean.iloc[matched_index]
                    original_name = matched_row["site_name"]
                    mdm_id = str(int(matched_row["site_mdm_id"]))
                    logger.info(
                        f"Fuzzy match: {original_name} (MDM ID: {mdm_id}) with score {score}"
                    )
                    matched_mdm_ids.append(mdm_id)
            else:
                logger.warning(f"No matches found for '{name}'")

    return matched_mdm_ids


def format_sales_section(
    site_sales_recent: pd.DataFrame, recent_months: List[int]
) -> str:
    """
    Format sales data section for a site in tabular format.

    Args:
        site_sales_recent: DataFrame with sales data for recent months
        recent_months: List of months to include (YYYYMM format)

    Returns:
        Formatted XML string with sales data in table structure
    """
    if site_sales_recent.empty or not recent_months:
        return "\n<sales_data_recent_months>No sales data available</sales_data_recent_months>\n"

    sales_section = "\n<sales_data_recent_months>\n"
    sales_section += f"  <months_included>{len(recent_months)}</months_included>\n"

    for month in sorted(recent_months, reverse=True):
        month_data = site_sales_recent[site_sales_recent["date_year_month"] == month]

        if month_data.empty:
            continue

        # Format month as "August 2025 (202508)"
        month_str = str(month)
        year = month_str[:4]
        month_num = month_str[4:6]
        month_names = {
            "01": "January",
            "02": "February",
            "03": "March",
            "04": "April",
            "05": "May",
            "06": "June",
            "07": "July",
            "08": "August",
            "09": "September",
            "10": "October",
            "11": "November",
            "12": "December",
        }
        month_name = month_names.get(month_num, "Unknown")
        formatted_month = f"{month_name} {year} ({month})"

        sales_section += f"  <month_{month}>\n"
        sales_section += f"    <date>{formatted_month}</date>\n"

        # Define advanced therapy drugs (with adv_therapy_share data)
        advanced_therapy_drugs = [
            "GAZYVA",
            "BENLYSTA",
            "RITUXAN",
            "RIABNI",
            "RUXIENCE",
            "TRUXIMA",
        ]

        # Advanced therapies table
        adv_therapy_data = month_data[
            month_data["product_brand_name"].isin(advanced_therapy_drugs)
        ]
        if not adv_therapy_data.empty:
            sales_section += "    <advanced_therapies>\n"
            sales_section += "      <table>\n"
            sales_section += "        <headers>\n"
            sales_section += "          <header>Product</header>\n"
            sales_section += "          <header>Volume (units)</header>\n"
            sales_section += "          <header>Product Share (%)</header>\n"
            sales_section += "          <header>Adv Therapy Share (%)</header>\n"
            sales_section += "        </headers>\n"
            for _, row in adv_therapy_data.iterrows():
                sales_section += "        <row>\n"
                sales_section += (
                    f"          <product>{row['product_brand_name']}</product>\n"
                )
                sales_section += (
                    f"          <volume>{int(row['product_qty'])}</volume>\n"
                )
                sales_section += f"          <product_share>{row['monthly_product_share'] * 100:.1f}</product_share>\n"
                adv_share_value = (
                    f"{row['monthly_adv_therapy_share'] * 100:.1f}"
                    if pd.notna(row["monthly_adv_therapy_share"])
                    else "N/A"
                )
                sales_section += f"          <adv_therapy_share>{adv_share_value}</adv_therapy_share>\n"
                sales_section += "        </row>\n"
            sales_section += "      </table>\n"
            sales_section += "    </advanced_therapies>\n"

        # Standard therapies table
        standard_therapy_data = month_data[
            ~month_data["product_brand_name"].isin(advanced_therapy_drugs)
        ]
        if not standard_therapy_data.empty:
            sales_section += "    <standard_therapies>\n"
            sales_section += "      <table>\n"
            sales_section += "        <headers>\n"
            sales_section += "          <header>Product</header>\n"
            sales_section += "          <header>Volume (units)</header>\n"
            sales_section += "          <header>Product Share (%)</header>\n"
            sales_section += "        </headers>\n"
            for _, row in standard_therapy_data.iterrows():
                sales_section += "        <row>\n"
                sales_section += (
                    f"          <product>{row['product_brand_name']}</product>\n"
                )
                sales_section += (
                    f"          <volume>{int(row['product_qty'])}</volume>\n"
                )
                sales_section += f"          <product_share>{row['monthly_product_share'] * 100:.1f}</product_share>\n"
                sales_section += "        </row>\n"
            sales_section += "      </table>\n"
            sales_section += "    </standard_therapies>\n"

        sales_section += f"  </month_{month}>\n"

    sales_section += "</sales_data_recent_months>\n"

    return sales_section


site_info_tool_instructions = """<get_site_info_tool_instructions>
- You can use the get_site_info tool to retrieve information about sites, hospitals, or clinics including:
    - Site details (name, address, location, etc.)
    - HCPs working at the site
    - Latest 10 interactions with HCPs at the site
    - Recent prescription sales data (last 3 months by default) for advanced and standard therapies
    - This is useful when you don't have the exact MDM ID or when the name might be slightly misspelled.
    - This tool also returns the latest 10 interactions with HCPs who work at these sites.
    - Sales data: By default, this tool includes recent prescription sales data from IQVIA (GAZYVA, RITUXAN, biosimilars, etc.).
        - IMPORTANT: Set include_sales=False when the user is NOT asking about sales volumes, product usage, market share, or competitor products.
        - Only keep include_sales=True (default) when the user explicitly asks about volumes, sales, GAZYVA usage, or competitor products.
        - Optionally set sales_months to control how many recent months to return (default: 3 months).
    - NOTE: Darwin data IS NOT present in the output of this tool.
- This tool accepts either site MDM IDs, site names, or both.
- When you provide site names, the tool uses fuzzy matching to find the top 3 closest matches for each name.
- This tool also includes last 5 Next Best Action (NBA) suggestions for the site.
- When available in the data, the tool returns an <actemra_site_metrics> section per site with: actemra_target_flag, Actemra IV+SC/IV/SC sales (2H'25), and Actemra IV/SC market share (Q4'25). Use this when the TAM asks about Actemra at a site.
- Sales data can be excluded by setting include_sales=False if not needed.
- IMPORTANT: Use this tool when asking about specific sites by name. Do NOT use get_analysis for single site lookups.
- IMPORTANT: Before calling this tool with a site name, try to get the full site name from the user if possible. If the user only provides a partial name, ask for clarification to improve match accuracy.
</get_site_info_tool_instructions>"""


@tool(description=site_info_tool_instructions)
async def get_site_info(
    user_id: Annotated[str, InjectedToolArg],
    site_mdm_ids: Optional[List[str]] = None,
    site_names: Optional[List[str]] = None,
    include_sales: bool = True,
    sales_months: int = 3,
):
    """
    Get all site information for a list of given site_mdm_ids or site_names or both

    If site_names are provided, then site_mdm_ids will be obtained using fuzzy matching algorithm.

    For each site_name, top 3 matches are returned.

    If both site_mdm_ids and site_names are provided, then both are used to get the site information.

    Sales data: Includes recent prescription sales data from IQVIA by default. AI should set include_sales=False when user doesn't request sales/volume information.

    Parameters:
        user_id: TAM user ID
        site_mdm_ids: List of site MDM IDs (optional)
        site_names: List of site names for fuzzy matching (optional)
        include_sales: Whether to include sales data (default: True)
        sales_months: Number of recent months to include (default: 3)
    """
    data_path = sync_user_data(user_id)
    dim_site = pd.read_csv(data_path / "dim_site.csv")
    dim_hcp = pd.read_csv(data_path / "dim_hcp.csv")
    fact_hcp_interactions = pd.read_csv(data_path / "fact_hcp_interactions.csv")

    # Load sales data if requested
    fact_sales = None
    recent_months = []
    if include_sales:
        try:
            sales_file = data_path / "fact_sales.csv"
            if sales_file.exists():
                fact_sales = pd.read_csv(sales_file)
                # Get the most recent N months
                all_months = sorted(
                    fact_sales["date_year_month"].unique(), reverse=True
                )
                recent_months = all_months[:sales_months]
            else:
                logger.info(
                    f"fact_sales.csv not found for {user_id}, skipping sales data"
                )
                include_sales = False
        except Exception as e:
            logger.warning(f"Error loading sales data: {e}")
            include_sales = False

    # Collect all MDM IDs from both sources
    all_mdm_ids = []

    if site_mdm_ids:
        all_mdm_ids.extend(site_mdm_ids)

    if site_names:
        fuzzy_matched_ids = fuzzy_match_site_names(site_names, dim_site)
        all_mdm_ids.extend(fuzzy_matched_ids)
        logger.info(f"Fuzzy matched IDs: {fuzzy_matched_ids}")

    # Remove duplicates while preserving order
    all_mdm_ids = list(dict.fromkeys(all_mdm_ids))

    if not all_mdm_ids:
        return {
            "context": "No site MDM IDs or names provided",
            "extra_kwargs": {
                "tool_display_name": "Get Site Info",
                "tool_details": None,
            },
        }

    # Process each site
    all_site_info = []

    for site_mdm_id in all_mdm_ids:
        dim_site_filtered = dim_site[dim_site["site_mdm_id"] == int(site_mdm_id)]

        # Check if site exists
        if dim_site_filtered.empty:
            logger.warning(f"No site found with mdm_id: {site_mdm_id}")
            continue

        site_info = f"<site_info_{site_mdm_id}>\n"

        # Add all site attributes (excluding Actemra columns, which are in a dedicated block below)
        actemra_cols_set = set(ACTEMRA_SITE_COLUMNS)
        for col in dim_site_filtered.columns:
            if col in actemra_cols_set:
                continue
            site_info += f"{col}: {dim_site_filtered[col].values[0]}\n"

        # Actemra-related metrics (when present in dim_site after preprocessing)
        present_actemra = [
            c for c in ACTEMRA_SITE_COLUMNS if c in dim_site_filtered.columns
        ]
        if present_actemra:
            site_info += "\n<actemra_site_metrics>\n"
            for col in present_actemra:
                val = dim_site_filtered[col].values[0]
                site_info += f"  {col}: {val}\n"
            site_info += "</actemra_site_metrics>\n"

        # Find all HCPs who work at this site
        hcps_at_site = dim_hcp[dim_hcp["site_mdm_id"] == int(site_mdm_id)]

        if not hcps_at_site.empty:
            # Get list of HCP IDs at this site
            hcp_ids = hcps_at_site["hcp_mdm_id"].tolist()

            # Create HCP ID to name mapping for quick lookup
            hcp_name_map = dict(
                zip(hcps_at_site["hcp_mdm_id"], hcps_at_site["hcp_name"])
            )

            # Get all interactions for these HCPs
            site_interactions = fact_hcp_interactions[
                fact_hcp_interactions["mdm_id"].isin(hcp_ids)
            ]

            if not site_interactions.empty:
                # Sort by date (most recent first) and limit to 10
                site_interactions_sorted = site_interactions.sort_values(
                    "crm_call_datetime", ascending=False
                ).head(10)

                total_count = len(site_interactions)
                shown_count = len(site_interactions_sorted)
                site_info += f"\n<interactions>(showing {shown_count} most recent out of {total_count} total)\n"
                ctr = 1
                for idx, row in site_interactions_sorted.iterrows():
                    site_info += f"<interaction_{ctr}>\n"
                    for col in site_interactions.columns:
                        site_info += f"{col}: {row[col]}\n"
                    # Add HCP name after mdm_id
                    hcp_name = hcp_name_map.get(row["mdm_id"], "Unknown")
                    site_info += f"hcp_name: {hcp_name}\n"
                    site_info += f"</interaction_{ctr}>\n"
                    ctr += 1
                site_info += "</interactions>\n"
            else:
                site_info += "\n<interactions>No interactions found for HCPs at this site</interactions>\n"
        else:
            site_info += "\n<hcps>No HCPs found at this site</hcps>\n"
            site_info += (
                "\n<interactions>No interactions (no HCPs at site)</interactions>\n"
            )

        # Add sales data if requested
        if include_sales and fact_sales is not None:
            site_sales = fact_sales[fact_sales["site_mdm_id"] == int(site_mdm_id)]
            site_sales_recent = site_sales[
                site_sales["date_year_month"].isin(recent_months)
            ]
            sales_section = format_sales_section(site_sales_recent, recent_months)
            site_info += sales_section

        site_info += f"</site_info_{site_mdm_id}>\n"
        all_site_info.append(
            {
                "info": site_info,
                "name": dim_site_filtered["site_name"].values[0],
                "mdm_id": site_mdm_id,
            }
        )

    if not all_site_info:
        return {
            "context": f"No sites found for the provided IDs: {', '.join(all_mdm_ids)}",
            "extra_kwargs": {
                "tool_display_name": "Get Site Info",
                "tool_details": None,
            },
        }

    # Combine all site information
    combined_info = "\n".join([site["info"] for site in all_site_info])

    # Prepare tool details (use first site if multiple)
    tool_details = SiteInfo(name=all_site_info[0]["name"])
    if len(all_site_info) > 1:
        # If multiple sites, include count in the name
        tool_details = SiteInfo(
            name=f"{all_site_info[0]['name']} (and {len(all_site_info) - 1} more)"
        )

    return_dict = {
        "context": combined_info,
        "extra_kwargs": {
            "tool_display_name": "Get Site Info",
            "tool_details": tool_details,
        },
    }
    return return_dict
