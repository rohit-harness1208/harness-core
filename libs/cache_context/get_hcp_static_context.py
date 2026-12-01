"""Legacy generic CSV context builder.

This module is no longer used by runtime structured-data paths after the
DB-only migration. Do not update it for structured-data behavior.
"""

from pathlib import Path

import pandas as pd

from libs.logging.logging import get_logger

logger = get_logger(__name__)


def get_territory_info(dim_tam: pd.DataFrame):
    """Get territory info from the dim_tam dataframe. Includes all ecosystems when a TAM is aligned to multiple."""
    if dim_tam.empty:
        return "<territory_info>\n</territory_info>"
    parts = []
    for i, (_, row) in enumerate(dim_tam.iterrows(), start=1):
        code = row["ecosystem_code"]
        name = row["ecosystem_name"]
        parts.append(f"Ecosystem {i} - Code: {code}, Name: {name}")
    territory_info = "<territory_info>\n" + "\n".join(parts) + "\n</territory_info>\n"
    return territory_info


def get_total_hcps_in_territory(dim_hcp: pd.DataFrame):
    """Get total HCPs in the territory"""
    total_hcps_in_territory = f"""<total_hcps_in_territory>
Total HCPs in Territory: {len(dim_hcp)}
</total_hcps_in_territory>
"""
    return total_hcps_in_territory


def get_total_sites_in_territory(dim_site: pd.DataFrame):
    """Get total sites in the territory"""
    total_sites_in_territory = f"""<total_sites_in_territory>
Total Sites in Territory: {len(dim_site)}
</total_sites_in_territory>
"""
    return total_sites_in_territory


def filter_hcps_by_tam(dim_hcp: pd.DataFrame, provider_user_id: str) -> pd.DataFrame:
    """Filter HCPs to only those aligned to this specific TAM"""
    if "tam" not in dim_hcp.columns:
        return dim_hcp

    # Filter HCPs where tam column matches the provider_user_id
    aligned_hcps = dim_hcp[dim_hcp["tam"] == provider_user_id]

    if aligned_hcps.empty:
        # If no aligned HCPs found, return original dataframe
        logger.warning(
            f"No HCPs found aligned to TAM {provider_user_id}, using all HCPs"
        )
        return dim_hcp

    return aligned_hcps


def format_hcp_section(
    df,
    title,
    limit,
    sort_column,
    hcp_detail_cols,
    latest_interaction_cols,
    section_description: str | None = None,
):
    """Format a section of HCPs into XML-like structure."""
    if df.empty:
        return ""

    # Convert sort column to numeric, handling any non-numeric values
    df = df.copy()
    df[sort_column] = pd.to_numeric(df[sort_column], errors="coerce")

    # Filter out rows where the sort column is 0 or NaN
    df_filtered = df[df[sort_column].notna() & (df[sort_column] > 0)].copy()

    if df_filtered.empty:
        return ""

    # Sort and limit
    df_filtered = df_filtered.sort_values(by=[sort_column], ascending=False).head(limit)

    section_str = f"\n<{title}>"
    if section_description:
        section_str += f"\n  <section_note>{section_description}</section_note>"
    ctr = 1
    for idx, row in df_filtered.iterrows():
        section_str += f"\n<hcp_{ctr}>\n"

        # HCP details section
        section_str += "  <hcp_details>\n"
        for col in hcp_detail_cols:
            section_str += f"    {col}: {row[col]}\n"
        section_str += "  </hcp_details>\n"

        # Latest interaction section
        section_str += "  <latest_interaction>\n"
        for col in latest_interaction_cols:
            section_str += f"    {col}: {row[col]}\n"
        section_str += "  </latest_interaction>\n"

        section_str += f"</hcp_{ctr}>\n"
        ctr += 1
    section_str += f"</{title}>"

    return section_str


def format_account_section(df, title, limit, sort_column, account_detail_cols):
    """Format a section of accounts into XML-like structure"""
    if df.empty:
        return ""

    # Convert sort column to numeric, handling any non-numeric values
    df = df.copy()
    df[sort_column] = pd.to_numeric(df[sort_column], errors="coerce")

    # Filter out rows where the sort column is 0 or NaN
    df_filtered = df[df[sort_column].notna() & (df[sort_column] > 0)].copy()

    if df_filtered.empty:
        return ""

    # Sort and limit
    df_filtered = df_filtered.sort_values(by=[sort_column], ascending=False).head(limit)

    section_str = f"\n<{title}>"
    ctr = 1
    for idx, row in df_filtered.iterrows():
        section_str += f"\n<account_{ctr}>\n"

        # Account details section
        section_str += "  <account_details>\n"
        for col in account_detail_cols:
            section_str += f"    {col}: {row[col]}\n"
        section_str += "  </account_details>\n"

        section_str += f"</account_{ctr}>\n"
        ctr += 1
    section_str += f"</{title}>"

    return section_str


def get_static_context(provider_user_id: str, data_path: Path):
    try:
        # Ensure data is available locally, sync from S3 if needed
        dim_hcp_all = pd.read_csv(data_path / "dim_hcp.csv")
        dim_site = pd.read_csv(data_path / "dim_site.csv")
        fact_hcp_interactions = pd.read_csv(data_path / "fact_hcp_interactions.csv")
        dim_tam = pd.read_csv(data_path / "dim_tam.csv")

        # Filter HCPs to only those aligned to this TAM
        dim_hcp = filter_hcps_by_tam(dim_hcp_all, provider_user_id)

        territory_info = get_territory_info(dim_tam)
        tam_user_id_str = f"""<tam_user_id>
{provider_user_id}
</tam_user_id>
"""
        total_hcps_in_territory = get_total_hcps_in_territory(dim_hcp_all)
        total_sites_in_territory = get_total_sites_in_territory(dim_site)

        # Add aligned HCP count
        aligned_hcp_count = f"""<aligned_hcps_count>
HCPs Aligned to This TAM: {len(dim_hcp)}
</aligned_hcps_count>
"""

        # Merge HCP interactions with HCP details for later use (using all HCPs for interaction lookup)
        fact_hcp_interactions_merged = pd.merge(
            fact_hcp_interactions,
            dim_hcp_all,
            left_on="mdm_id",
            right_on="hcp_mdm_id",
            how="left",
        )

        # Get latest interaction for each HCP
        fact_hcp_interactions_latest = (
            fact_hcp_interactions.sort_values("crm_call_datetime", ascending=False)
            .groupby("mdm_id", as_index=False)
            .first()
        )

        # Merge aligned HCP data with latest interactions
        dim_hcp_with_interactions = pd.merge(
            dim_hcp,
            fact_hcp_interactions_latest,
            left_on="hcp_mdm_id",
            right_on="mdm_id",
            how="left",
        )

        # Define columns for HCP details
        hcp_detail_cols = [
            "hcp_mdm_id",
            "hcp_name",
            "account_priority",
            "primary_phyn_spcl_desc",
            "site_name",
            "site_city",
            "total_diagnosed_ln_patient_count",
            "advanced_therapy_for_ln_patients_count",
            "standard_therapy_for_ln_patients_count",
            "benlysta_sc",
            "benlysta_iv",
            "rtx_or_biosimilars",
            "saphnelo",
        ]

        latest_interaction_cols = [
            "crm_user_name",
            "crm_call_datetime",
            "crm_call_topic",
            "crm_product_name",
            "crm_call_notes",
            "aggregated_notes",
            "crm_insight_text",
        ]

        # Generate HCP sections (list is restricted to HCPs aligned to this TAM)
        hcp_ln_volume = format_hcp_section(
            dim_hcp_with_interactions,
            "top_10_hcps_by_ln_patient_volume",
            10,
            "total_diagnosed_ln_patient_count",
            hcp_detail_cols,
            latest_interaction_cols,
            section_description="Restricted to HCPs aligned to this TAM only.",
        )

        # Define columns for Account details
        account_detail_cols = [
            "site_mdm_id",
            "site_name",
            "site_address_1",
            "site_city",
            "site_state",
            "site_zip",
            "site_type",
            "site_sub_type",
            "account_priority",
            "number_of_unique_patients_diagnosed",
            "number_of_unique_standard_therapy_patients",
            "number_of_unique_advanced_therapy_patients",
            "total_number_of_hcp",
            "number_of_all_rheums",
            "number_of_all_nephs",
            "benlysta_sc",
            "benlysta_iv",
            "rtx_or_biosimilars",
            "saphnelo",
        ]

        # Add computed column for total Benlysta in dim_site
        dim_site["total_benlysta"] = dim_site["benlysta_sc"].fillna(0) + dim_site[
            "benlysta_iv"
        ].fillna(0)

        # Generate Account sections
        account_ln_volume = format_account_section(
            dim_site,
            "top_10_accounts_by_ln_patient_volume",
            10,
            "number_of_unique_patients_diagnosed",
            account_detail_cols,
        )

        account_benlysta_volume = format_account_section(
            dim_site,
            "top_3_accounts_by_benlysta_volume",
            3,
            "total_benlysta",
            account_detail_cols,
        )

        account_saphnelo_volume = format_account_section(
            dim_site,
            "top_3_accounts_by_saphnelo_volume",
            3,
            "saphnelo",
            account_detail_cols,
        )

        # Generate last 10 interactions for this TAM
        interaction_cols_required = [
            "crm_call_datetime",
            "hcp_mdm_id",
            "hcp_name",
            "crm_user_name",
            "primary_phyn_spcl_desc",
            "site_name",
            "site_city",
            "crm_call_topic",
            "crm_product_name",
            "crm_call_notes",
            "aggregated_notes",
            "crm_insight_text",
        ]

        fact_hcp_interactions_filtered = fact_hcp_interactions_merged[
            fact_hcp_interactions_merged["crm_user_id"] == provider_user_id
        ]
        fact_hcp_interactions_filtered = fact_hcp_interactions_filtered.sort_values(
            by=["crm_call_datetime"], ascending=False
        )
        fact_hcp_interactions_filtered = fact_hcp_interactions_filtered.head(10)[
            interaction_cols_required
        ]

        hcp_interactions_str = "\n<last_10_interactions_for_this_tam>"
        ctr = 1
        for idx, row in fact_hcp_interactions_filtered.iterrows():
            hcp_interactions_str += f"\n<interaction_{ctr}>\n"
            for col in fact_hcp_interactions_filtered.columns:
                hcp_interactions_str += f"  {col}: {row[col]}\n"
            hcp_interactions_str += f"</interaction_{ctr}>\n"
            ctr += 1
        hcp_interactions_str += "</last_10_interactions_for_this_tam>"

        # Assemble all sections
        static_context = (
            territory_info
            + "\n"
            + tam_user_id_str
            + total_hcps_in_territory
            + "\n"
            + aligned_hcp_count
            + "\n"
            + total_sites_in_territory
            + "\n"
            + hcp_ln_volume
            + "\n"
            + account_ln_volume
            + "\n"
            + account_benlysta_volume
            + "\n"
            + account_saphnelo_volume
            + "\n"
            + hcp_interactions_str
        )

        return static_context
    except Exception as e:
        logger.error(f"Error while getting static context: {e}")
        return None
