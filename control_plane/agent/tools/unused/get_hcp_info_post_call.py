# UNUSED: no callers on dev as of 2026-11-03; copied by the copy rule, review after
# the refactor. Copied from libs/workflow/tools/get_hcp_info_post_call.py.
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


class HCPInfo(BaseModel):
    name: str


def fuzzy_match_hcp_names(
    hcp_names: List[str], dim_hcp: pd.DataFrame, top_n: int = 3
) -> List[str]:
    """
    Match HCP names against the dim_hcp dataframe and return matching MDM IDs.
    First checks for exact substring matches (case-insensitive), then falls back to fuzzy matching.
    Returns top N matches for each input name.

    Args:
        hcp_names: List of HCP names to match
        dim_hcp: DataFrame containing HCP data with 'hcp_name' and 'hcp_mdm_id' columns
        top_n: Number of top matches to return for each name. Default is 3.

    Returns:
        List of matched HCP MDM IDs as strings
    """
    matched_mdm_ids = []

    # Create a lowercase version for matching while keeping original for reference
    dim_hcp_clean = dim_hcp.dropna(subset=["hcp_name"]).copy()
    dim_hcp_clean["hcp_name_lower"] = dim_hcp_clean["hcp_name"].str.lower()

    for name in hcp_names:
        # Convert input name to lowercase for matching
        name_lower = name.lower().strip()

        # First, try exact substring matching
        exact_matches = dim_hcp_clean[
            dim_hcp_clean["hcp_name_lower"].str.contains(
                name_lower, regex=False, na=False
            )
        ]

        if not exact_matches.empty:
            # Found exact matches, use up to top_n of them
            logger.info(f"Found {len(exact_matches)} exact matches for '{name}':")
            for idx, row in exact_matches.head(top_n).iterrows():
                original_name = row["hcp_name"]
                mdm_id = str(row["hcp_mdm_id"])
                logger.info(f"Exact match: {original_name} (MDM ID: {mdm_id})")
                logger.info(f"  - '{original_name}' (MDM ID: {mdm_id}) [exact match]")
                matched_mdm_ids.append(mdm_id)
        else:
            # No exact matches, fall back to fuzzy matching
            logger.info(f"No exact matches for '{name}', using fuzzy matching")
            all_hcp_names_lower = dim_hcp_clean["hcp_name_lower"].tolist()

            results = process.extract(
                name_lower, all_hcp_names_lower, scorer=fuzz.ratio, limit=top_n
            )

            if results:
                logger.info(f"Found {len(results)} fuzzy matches for '{name}':")
                for matched_name_lower, score, matched_index in results:
                    # Get the original name and MDM ID using the matched index
                    matched_row = dim_hcp_clean.iloc[matched_index]
                    original_name = matched_row["hcp_name"]
                    mdm_id = str(matched_row["hcp_mdm_id"])
                    logger.info(
                        f"Fuzzy match: {original_name} (MDM ID: {mdm_id}) with score {score}"
                    )
                    logger.info(
                        f"  - '{original_name}' (MDM ID: {mdm_id}) with score {score}"
                    )
                    matched_mdm_ids.append(mdm_id)
            else:
                logger.warning(f"No matches found for '{name}'")

    return matched_mdm_ids


@tool
async def get_hcp_info_post_call(
    user_id: Annotated[str, InjectedToolArg],
    hcp_mdm_ids: Optional[list[str]] = None,
    hcp_names: Optional[list[str]] = None,
):
    """
    Get selected hcp information for a list of given hcp_mdm_ids or hcp_names or both

    If hcp_names are provided, then hcp_mdm_ids will be obtained using fuzzy matching algorithm.

    For each hcp_name, top 3 matches are returned.

    If both hcp_mdm_ids and hcp_names are provided, then both are used to get the hcp information.
    """

    select_columns = [
        "hcp_mdm_id",
        "hcp_name",
        "primary_phyn_spcl_desc",
        "hcp_city",
        "hcp_state",
        "hcp_zip",
        "site_name",
        "site_city",
        "site_state",
        "site_mdm_id",
        "corp_mdm_id",
    ]

    data_path = sync_user_data(user_id)

    dim_hcp = pd.read_csv(data_path / "dim_hcp.csv")

    # Load dim_site.csv for actemra_target_flag lookup
    dim_site_path = data_path / "dim_site.csv"
    dim_site = None
    if dim_site_path.exists():
        dim_site = pd.read_csv(dim_site_path)

    # Collect all MDM IDs from both sources
    all_mdm_ids = []

    if hcp_mdm_ids:
        all_mdm_ids.extend(hcp_mdm_ids)

    if hcp_names:
        fuzzy_matched_ids = fuzzy_match_hcp_names(hcp_names, dim_hcp)
        all_mdm_ids.extend(fuzzy_matched_ids)
        logger.info(f"Fuzzy matched IDs: {fuzzy_matched_ids}")

    # Remove duplicates while preserving order
    all_mdm_ids = list(dict.fromkeys(all_mdm_ids))

    if not all_mdm_ids:
        return {
            "context": "No HCP MDM IDs or names provided",
            "extra_kwargs": {
                "tool_display_name": "Get HCP Info",
                "tool_details": None,
            },
        }

    # Process each HCP
    all_hcp_info = []

    for hcp_mdm_id in all_mdm_ids:
        dim_hcp_filtered = dim_hcp[dim_hcp["hcp_mdm_id"] == int(hcp_mdm_id)]

        # Check if HCP exists
        if dim_hcp_filtered.empty:
            logger.warning(f"No HCP found with mdm_id: {hcp_mdm_id}")
            continue

        hcp_info = f"<hcp_info_{hcp_mdm_id}>\n"

        # Add HCP dimension data
        for col in dim_hcp_filtered.columns:
            if col not in select_columns:
                continue
            hcp_info += f"{col}: {dim_hcp_filtered[col].values[0]}\n"

        # Look up actemra_target_flag from dim_site if available
        site_mdm_id = (
            dim_hcp_filtered["site_mdm_id"].values[0]
            if "site_mdm_id" in dim_hcp_filtered.columns
            else None
        )
        actemra_target_flag = "N"  # Default to N if not found
        if dim_site is not None and pd.notna(site_mdm_id):
            site_row = dim_site[dim_site["site_mdm_id"] == int(site_mdm_id)]
            if not site_row.empty and "actemra_target_flag" in site_row.columns:
                flag_value = site_row["actemra_target_flag"].values[0]
                if pd.notna(flag_value):
                    actemra_target_flag = str(flag_value).strip().upper()
        hcp_info += f"actemra_target_flag: {actemra_target_flag}\n"

        hcp_info += f"</hcp_info_{hcp_mdm_id}>\n"
        all_hcp_info.append(
            {
                "info": hcp_info,
                "name": dim_hcp_filtered["hcp_name"].values[0],
                "mdm_id": hcp_mdm_id,
            }
        )

    if not all_hcp_info:
        return {
            "context": f"No HCPs found for the provided IDs: {', '.join(all_mdm_ids)}",
            "extra_kwargs": {
                "tool_display_name": "Get HCP Info for Post Call",
                "tool_details": None,
            },
        }

    # Combine all HCP information
    combined_info = "\n".join([hcp["info"] for hcp in all_hcp_info])

    # Prepare tool details (use first HCP if multiple)
    tool_details = HCPInfo(name=all_hcp_info[0]["name"])
    if len(all_hcp_info) > 1:
        # If multiple HCPs, include count in the name
        tool_details = HCPInfo(
            name=f"{all_hcp_info[0]['name']} (and {len(all_hcp_info) - 1} more)"
        )

    return_dict = {
        "context": combined_info,
        "extra_kwargs": {
            "tool_display_name": "Get HCP Info for Post Call",
            "tool_details": tool_details,
        },
    }
    return return_dict
