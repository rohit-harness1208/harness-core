# UNUSED: no callers on dev as of 2026-11-03; copied by the copy rule, review after
# the refactor. Copied from libs/workflow/tools/get_hcp_info.py.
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


def format_publications_section(
    hcp_mdm_id: str,
    fact_hcp_publications: pd.DataFrame,
    dim_hcp: pd.DataFrame,
    publications_limit: int,
    include_collaborators: bool,
) -> str:
    """
    Format the publications section for an HCP.

    Args:
        hcp_mdm_id: HCP MDM ID
        fact_hcp_publications: DataFrame with publication data
        dim_hcp: DataFrame with HCP data (for collaborator lookup)
        publications_limit: Number of recent publications to include
        include_collaborators: Whether to include collaborators section

    Returns:
        Formatted XML string with publications data
    """
    hcp_pubs = fact_hcp_publications[fact_hcp_publications["hcp_id"] == int(hcp_mdm_id)]

    if hcp_pubs.empty:
        return "\n<publications>No publications found</publications>\n"

    # Calculate summary statistics
    total_pubs = len(hcp_pubs)
    ln_pubs = (
        int(hcp_pubs["is_lupus_nephritis"].sum())
        if "is_lupus_nephritis" in hcp_pubs.columns
        else 0
    )
    neph_pct = (
        round(hcp_pubs["is_nephrology"].mean() * 100, 1)
        if "is_nephrology" in hcp_pubs.columns
        else 0
    )
    rheum_pct = (
        round(hcp_pubs["is_rheumatology"].mean() * 100, 1)
        if "is_rheumatology" in hcp_pubs.columns
        else 0
    )
    immuno_pct = (
        round(hcp_pubs["is_immunology"].mean() * 100, 1)
        if "is_immunology" in hcp_pubs.columns
        else 0
    )
    trial_pubs_count = (
        int(hcp_pubs["is_clinical_trial"].sum())
        if "is_clinical_trial" in hcp_pubs.columns
        else 0
    )

    # Get last published date (coerce to datetime to handle mixed str/float in pub_date)
    if "pub_date" in hcp_pubs.columns:
        pub_dates = pd.to_datetime(
            hcp_pubs["pub_date"], format="mixed", errors="coerce"
        )
        last_pub_val = pub_dates.max()
        last_pub = last_pub_val if not pd.isna(last_pub_val) else "Unknown"
    else:
        last_pub = "Unknown"

    # Get year range
    if "pub_date" in hcp_pubs.columns:
        try:
            years = pd.to_datetime(
                hcp_pubs["pub_date"], format="mixed", errors="coerce"
            ).dt.year
            year_min = int(years.min()) if not years.isna().all() else "Unknown"
            year_max = int(years.max()) if not years.isna().all() else "Unknown"
            year_range = f"{year_min}-{year_max}"
        except:
            year_range = "Unknown"
    else:
        year_range = "Unknown"

    # Build publications section
    pubs_section = "\n<publications>\n"

    # Summary
    pubs_section += "  <summary>\n"
    pubs_section += f"    total_publications: {total_pubs}\n"
    pubs_section += f"    ln_publications: {ln_pubs}\n"
    pubs_section += f"    nephrology_focus: {neph_pct}%\n"
    pubs_section += f"    rheumatology_focus: {rheum_pct}%\n"
    pubs_section += f"    immunology_focus: {immuno_pct}%\n"
    pubs_section += f"    clinical_trial_publications: {trial_pubs_count}\n"
    pubs_section += f"    last_published: {last_pub}\n"
    pubs_section += f"    publication_years_range: {year_range}\n"
    pubs_section += "  </summary>\n"

    # Research focus
    focus_areas = []
    if neph_pct > 0:
        focus_areas.append(f"Nephrology ({neph_pct}%)")
    if rheum_pct > 0:
        focus_areas.append(f"Rheumatology ({rheum_pct}%)")
    if immuno_pct > 0:
        focus_areas.append(f"Immunology ({immuno_pct}%)")

    # Get top journals
    if "journal" in hcp_pubs.columns:
        top_journals = hcp_pubs["journal"].value_counts().head(3).index.tolist()
    else:
        top_journals = []

    pubs_section += "  <research_focus>\n"
    pubs_section += f"    primary_topics: {focus_areas}\n"
    pubs_section += f"    ln_focus_percentage: {round((ln_pubs / total_pubs * 100), 1) if total_pubs > 0 else 0}%\n"
    pubs_section += f"    top_journals: {top_journals}\n"
    pubs_section += "  </research_focus>\n"

    # Recent publications (sort by coerced datetime to handle mixed str/float in pub_date)
    if "pub_date" in hcp_pubs.columns:
        _pub_dt = pd.to_datetime(hcp_pubs["pub_date"], format="mixed", errors="coerce")
        recent_pubs = (
            hcp_pubs.assign(_pub_dt=_pub_dt)
            .sort_values("_pub_dt", ascending=False)
            .drop(columns=["_pub_dt"])
            .head(publications_limit)
        )
    else:
        recent_pubs = hcp_pubs.head(publications_limit)

    pubs_section += f'  <recent_publications limit="{publications_limit}">\n'
    for idx, (_, row) in enumerate(recent_pubs.iterrows(), 1):
        pubs_section += f"    <pub_{idx}>\n"
        if "pmid" in row:
            pubs_section += f"      pmid: {row['pmid']}\n"
        if "title" in row:
            pubs_section += f"      title: {row['title']}\n"
        if "journal" in row:
            pubs_section += f"      journal: {row['journal']}\n"
        if "pub_date" in row:
            pubs_section += f"      pub_date: {row['pub_date']}\n"
        if "pub_url" in row:
            pubs_section += f"      pub_url: {row['pub_url']}\n"

        # Topics
        topics = []
        if row.get("is_lupus_nephritis"):
            topics.append("lupus_nephritis")
        if row.get("is_immunology"):
            topics.append("immunology")
        if row.get("is_rheumatology"):
            topics.append("rheumatology")
        if row.get("is_nephrology"):
            topics.append("nephrology")
        pubs_section += f"      topics: {topics}\n"

        if "total_coauthors" in row:
            pubs_section += f"      total_coauthors: {row['total_coauthors']}\n"
        if "is_clinical_trial" in row:
            pubs_section += f"      is_clinical_trial: {row['is_clinical_trial']}\n"

        pubs_section += f"    </pub_{idx}>\n"
    pubs_section += "  </recent_publications>\n"

    # Collaborators in territory (if enabled)
    if include_collaborators:
        pubs_section += "  <collaborators_in_territory>\n"

        # Parse matched collaborators from all publications
        collaborator_counts = {}
        for _, row in hcp_pubs.iterrows():
            if pd.notna(row.get("matched_collaborator_names")) and pd.notna(
                row.get("matched_collaborator_ids")
            ):
                try:
                    names = str(row["matched_collaborator_names"]).split("; ")
                    ids = str(row["matched_collaborator_ids"]).split("; ")

                    for name, collab_id in zip(names, ids):
                        if name and collab_id:
                            key = (collab_id.strip(), name.strip())
                            collaborator_counts[key] = (
                                collaborator_counts.get(key, 0) + 1
                            )
                except Exception as e:
                    logger.warning(f"Error parsing collaborators: {e}")
                    continue

        # Sort by count and get top 5
        top_collaborators = sorted(
            collaborator_counts.items(), key=lambda x: x[1], reverse=True
        )[:5]

        for idx, ((collab_id, collab_name), count) in enumerate(top_collaborators, 1):
            pubs_section += f"    <collaborator_{idx}>\n"

            # Try to get HCP info if collaborator is in dim_hcp
            try:
                collab_hcp = dim_hcp[dim_hcp["hcp_mdm_id"] == int(collab_id)]
                if not collab_hcp.empty:
                    pubs_section += f"      hcp_id: {collab_id}\n"
                    pubs_section += f"      name: {collab_name}\n"
                    pubs_section += f"      co_authored_papers: {count}\n"
                    if "site_name" in collab_hcp.columns:
                        pubs_section += (
                            f"      site: {collab_hcp['site_name'].values[0]}\n"
                        )
                    if "primary_phyn_spcl_desc" in collab_hcp.columns:
                        pubs_section += f"      specialty: {collab_hcp['primary_phyn_spcl_desc'].values[0]}\n"
                else:
                    # Collaborator not in dim_hcp (might be external)
                    pubs_section += f"      name: {collab_name}\n"
                    pubs_section += f"      co_authored_papers: {count}\n"
                    pubs_section += "      in_territory: Unknown\n"
            except:
                pubs_section += f"      name: {collab_name}\n"
                pubs_section += f"      co_authored_papers: {count}\n"

            pubs_section += f"    </collaborator_{idx}>\n"

        pubs_section += "  </collaborators_in_territory>\n"

    # Clinical trial involvement
    if trial_pubs_count > 0:
        trial_pubs = hcp_pubs[hcp_pubs["is_clinical_trial"] == True]

        # Get unique sponsors, phases, NCT IDs
        trial_sponsors = (
            trial_pubs["trial_sponsor"].dropna().unique().tolist()
            if "trial_sponsor" in trial_pubs.columns
            else []
        )
        trial_phases = (
            trial_pubs["trial_phase"].dropna().unique().tolist()
            if "trial_phase" in trial_pubs.columns
            else []
        )
        nct_ids = (
            trial_pubs["nct_id"].dropna().unique().tolist()
            if "nct_id" in trial_pubs.columns
            else []
        )

        pubs_section += "  <clinical_trial_involvement>\n"
        pubs_section += f"    total_trial_publications: {trial_pubs_count}\n"
        pubs_section += f"    trial_sponsors: {trial_sponsors}\n"
        pubs_section += f"    trial_phases: {trial_phases}\n"
        pubs_section += f"    nct_ids: {nct_ids}\n"

        # List trial publications
        pubs_section += "    <trial_publications>\n"
        for idx, (_, row) in enumerate(trial_pubs.iterrows(), 1):
            pubs_section += f"      <trial_pub_{idx}>\n"
            if "pmid" in row:
                pubs_section += f"        pmid: {row['pmid']}\n"
            if "title" in row:
                pubs_section += f"        title: {row['title']}\n"
            if "nct_id" in row and pd.notna(row["nct_id"]):
                pubs_section += f"        nct_id: {row['nct_id']}\n"
            if "trial_sponsor" in row and pd.notna(row["trial_sponsor"]):
                pubs_section += f"        trial_sponsor: {row['trial_sponsor']}\n"
            if "trial_phase" in row and pd.notna(row["trial_phase"]):
                pubs_section += f"        trial_phase: {row['trial_phase']}\n"
            if "pub_date" in row:
                pubs_section += f"        pub_date: {row['pub_date']}\n"
            if "pub_url" in row:
                pubs_section += f"        pub_url: {row['pub_url']}\n"
            pubs_section += f"      </trial_pub_{idx}>\n"
        pubs_section += "    </trial_publications>\n"
        pubs_section += "  </clinical_trial_involvement>\n"

    pubs_section += "</publications>\n"

    return pubs_section


hcp_info_tool_instructions = """- Use the get_hcp_info tool to retrieve comprehensive information about one or more HCPs.
- This tool accepts either HCP MDM IDs, HCP names, or both.
- When searching by name, it first looks for exact matches, then falls back to fuzzy matching if needed.
- For name searches, it returns the top 3 closest matches to handle ambiguous or partial names.
- Publications data: By default, this tool includes HCP publications data (recent publications, research interests, clinical trial involvement, collaborators in territory).
    - IMPORTANT: Set include_publications=False when the user is NOT asking about publications, research, clinical trials, or collaborators.
    - Only keep include_publications=True (default) when the user explicitly asks about publications, research interests, clinical trials, or collaborators.
    - Optionally set publications_limit to control how many recent publications to return (default: 5 publications).
    - Collaborators: By default, collaborator network analysis is included when publications are requested.
        - Set include_collaborators=False when the user is NOT specifically asking about collaborators or co-authors.
        - Only keep include_collaborators=True (default) when the user asks "Who does Dr. X collaborate with?" or similar collaboration queries.
    - Examples of when to include publications: "What has Dr. X published?", "What are Dr. X's research interests?", "Who does Dr. X collaborate with?", "Is Dr. X involved in clinical trials?"
    - Examples of when to exclude publications (set include_publications=False): "What's Dr. X's specialty?", "How many LN patients does Dr. X have?", "Where does Dr. X work?"
- This tool gets preference when you want complete information about specific HCPs.
- This tool also includes last 5 Next Best Action (NBA) suggestions for the HCP.
- The tool returns actemra_target_flag (Y/N) per HCP indicating whether the HCP's site is part of the Actemra target. Follow tenant-specific instructions for how to use this flag.
- Before calling this tool with an HCP name, try to get both the first name and last name from the user if possible. If the user only provides a partial name, ask for clarification to improve match accuracy."""


@tool(description=hcp_info_tool_instructions)
async def get_hcp_info(
    user_id: Annotated[str, InjectedToolArg],
    hcp_mdm_ids: Optional[list[str]] = None,
    hcp_names: Optional[list[str]] = None,
    include_publications: bool = True,
    publications_limit: int = 5,
    include_collaborators: bool = True,
):
    """
    Get all hcp information for a list of given hcp_mdm_ids or hcp_names or both

    If hcp_names are provided, then hcp_mdm_ids will be obtained using fuzzy matching algorithm.

    For each hcp_name, top 3 matches are returned.

    If both hcp_mdm_ids and hcp_names are provided, then both are used to get the hcp information.

    Publications data: Includes HCP publications data by default. AI should set include_publications=False when user doesn't request publications.

    Parameters:
        user_id: User ID for data access
        hcp_mdm_ids: List of HCP MDM IDs (optional)
        hcp_names: List of HCP names for fuzzy matching (optional)
        include_publications: Whether to include publications data (default: True - AI should set to False when not requested)
        publications_limit: Number of recent publications to include (default: 5)
        include_collaborators: Whether to include collaborator network (default: True)
    """

    logger.debug(
        f"Publications requested: {include_publications}, limit: {publications_limit}, collaborators: {include_collaborators}"
    )

    data_path = sync_user_data(user_id)

    dim_hcp = pd.read_csv(data_path / "dim_hcp.csv")
    fact_hcp_interactions = pd.read_csv(data_path / "fact_hcp_interactions.csv")
    fact_nba = pd.read_csv(data_path / "fact_nba.csv")

    # Load dim_site for actemra_target_flag lookup (HCP's site is Actemra target when flag is Y)
    dim_site_path = data_path / "dim_site.csv"
    dim_site = None
    if dim_site_path.exists():
        dim_site = pd.read_csv(dim_site_path)

    # Load publications data if needed
    fact_hcp_publications = None
    if include_publications:
        try:
            pubs_file = data_path / "fact_hcp_publications.csv"
            if pubs_file.exists():
                fact_hcp_publications = pd.read_csv(pubs_file)
                logger.debug(f"Loaded {len(fact_hcp_publications)} publication records")
            else:
                logger.warning(f"Publications file not found at {pubs_file}")
                include_publications = False
        except Exception as e:
            logger.error(f"Error loading publications data: {e}")
            include_publications = False

    # Collect all MDM IDs from both sources
    all_mdm_ids = []

    if hcp_mdm_ids:
        all_mdm_ids.extend(hcp_mdm_ids)

    if hcp_names:
        fuzzy_matched_ids = fuzzy_match_hcp_names(hcp_names, dim_hcp)
        all_mdm_ids.extend(fuzzy_matched_ids)
        logger.debug(f"Fuzzy matched IDs: {fuzzy_matched_ids}")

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
        fact_nba_filtered = fact_nba[fact_nba["mdm_id"] == int(hcp_mdm_id)]

        # Get last n NBA suggestions
        num_nba_suggestions = 5
        fact_nba_filtered = fact_nba_filtered.sort_values(
            "published_date", ascending=False
        ).head(num_nba_suggestions)

        # Check if HCP exists
        if dim_hcp_filtered.empty:
            logger.warning(f"No HCP found with mdm_id: {hcp_mdm_id}")
            continue

        fact_hcp_interactions_filtered = fact_hcp_interactions[
            fact_hcp_interactions["mdm_id"] == int(hcp_mdm_id)
        ]

        hcp_info = f"<hcp_info_{hcp_mdm_id}>\n"

        # Add HCP dimension data
        for col in dim_hcp_filtered.columns:
            hcp_info += f"{col}: {dim_hcp_filtered[col].values[0]}\n"

        # Look up actemra_target_flag from dim_site (Y = HCP's site is part of Actemra target)
        site_mdm_id = (
            dim_hcp_filtered["site_mdm_id"].values[0]
            if "site_mdm_id" in dim_hcp_filtered.columns
            else None
        )
        actemra_target_flag = "N"
        if dim_site is not None and pd.notna(site_mdm_id):
            site_row = dim_site[dim_site["site_mdm_id"] == int(site_mdm_id)]
            if not site_row.empty and "actemra_target_flag" in site_row.columns:
                flag_value = site_row["actemra_target_flag"].values[0]
                if pd.notna(flag_value):
                    actemra_target_flag = str(flag_value).strip().upper()
        hcp_info += f"actemra_target_flag: {actemra_target_flag}\n"

        # Add interaction data
        if not fact_hcp_interactions_filtered.empty:
            hcp_info += (
                f"\n<interactions>({len(fact_hcp_interactions_filtered)} total)\n"
            )
            ctr = 1
            for idx, row in fact_hcp_interactions_filtered.iterrows():
                hcp_info += f"<interaction_{ctr}>\n"
                for col in fact_hcp_interactions_filtered.columns:
                    hcp_info += f"{col}: {row[col]}\n"
                hcp_info += f"</interaction_{ctr}>\n"
                ctr += 1
            hcp_info += "</interactions>\n"
        else:
            hcp_info += "\n<interactions>No interactions found</interactions>\n"

        # Add NBA suggestions data
        if not fact_nba_filtered.empty:
            hcp_info += f"\n<nba_suggestions>Latest {num_nba_suggestions} NBA suggestions for this HCP\n"
            ctr = 1
            for idx, row in fact_nba_filtered.iterrows():
                hcp_info += f"<nba_suggestion_{ctr}>\n"
                for col in fact_nba_filtered.columns:
                    hcp_info += f"{col}: {row[col]}\n"
                hcp_info += f"</nba_suggestion_{ctr}>\n"
                ctr += 1
            hcp_info += "</nba_suggestions>\n"
        else:
            hcp_info += (
                "\n<nba_suggestions>No NBA suggestions found</nba_suggestions>\n"
            )

        # Add publications data if enabled
        if include_publications and fact_hcp_publications is not None:
            publications_section = format_publications_section(
                hcp_mdm_id,
                fact_hcp_publications,
                dim_hcp,
                publications_limit,
                include_collaborators,
            )
            hcp_info += publications_section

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
                "tool_display_name": "Get HCP Info",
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
            "tool_display_name": "Get HCP Info",
            "tool_details": tool_details,
        },
    }
    return return_dict
