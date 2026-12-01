"""Legacy generic CSV context builder.

This module is no longer used by runtime structured-data paths after the
DB-only migration. Do not update it for structured-data behavior.
"""

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from libs.logging.logging import get_logger

logger = get_logger(__name__)


def get_nba_static_context(data_path: Path):
    try:
        # Ensure data is available locally, sync from S3 if needed
        fact_nba = pd.read_csv(data_path / "fact_nba.csv")
        dim_hcp = pd.read_csv(data_path / "dim_hcp.csv")
        dim_site = pd.read_csv(data_path / "dim_site.csv")

        required_hcp_cols = [
            "hcp_mdm_id",
            "hcp_name",
            "hcp_city",
            "hcp_state",
        ]

        required_site_cols = [
            "site_mdm_id",
            "site_name",
            "site_city",
            "site_state",
        ]

        last_n_days = 7
        # 2025-10-23 format
        last_n_days_list = [
            (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range(last_n_days)
        ]

        fact_nba_filtered = fact_nba[fact_nba["published_date"].isin(last_n_days_list)]

        fact_nba_filtered_hcp = fact_nba_filtered.copy()
        fact_nba_filtered_site = fact_nba_filtered.copy()

        fact_nba_filtered_hcp = pd.merge(
            fact_nba_filtered_hcp,
            dim_hcp[required_hcp_cols],
            left_on="mdm_id",
            right_on="hcp_mdm_id",
            how="inner",
        )
        # drop mdm_id column
        fact_nba_filtered_hcp = fact_nba_filtered_hcp.drop(columns=["mdm_id"])
        # sort by published_date in descending order
        fact_nba_filtered_hcp = fact_nba_filtered_hcp.sort_values(
            "published_date", ascending=False
        )

        fact_nba_filtered_site = pd.merge(
            fact_nba_filtered_site,
            dim_site[required_site_cols],
            left_on="mdm_id",
            right_on="site_mdm_id",
            how="inner",
        )
        # drop mdm_id column
        fact_nba_filtered_site = fact_nba_filtered_site.drop(columns=["mdm_id"])
        # sort by published_date in descending order
        fact_nba_filtered_site = fact_nba_filtered_site.sort_values(
            "published_date", ascending=False
        )

        static_context = ""

        static_context += f"<last_{last_n_days}_day_nba_suggestions_at_hcp_level>\n"
        if len(fact_nba_filtered_hcp) > 0:
            for index, row in fact_nba_filtered_hcp.iterrows():
                static_context += "<nba_suggestion>\n"
                static_context += f"hcp_name: {row['hcp_name']}\n"
                static_context += f"hcp_city: {row['hcp_city']}\n"
                static_context += f"hcp_state: {row['hcp_state']}\n"
                static_context += f"action_taken: {row['action_taken']}\n"
                static_context += f"published_date: {row['published_date']}\n"
                static_context += f"channel: {row['channel']}\n"
                static_context += f"dismissed_reasons: {row['dismissed_reasons']}\n"
                static_context += f"alert_program_name: {row['alert_program_name']}\n"
                static_context += f"product_brand_name: {row['product_brand_name']}\n"
                static_context += f"reason_text: {row['reason_text']}\n"
                static_context += "</nba_suggestion>\n"
        else:
            static_context += "No NBA suggestions found at hcp level"
        static_context += f"</last_{last_n_days}_day_nba_suggestions_at_hcp_level>\n"

        static_context += f"<last_{last_n_days}_day_nba_suggestions_at_site_level>\n"
        if len(fact_nba_filtered_site) > 0:
            for index, row in fact_nba_filtered_site.iterrows():
                static_context += "<nba_suggestion>\n"
                static_context += f"site_name: {row['site_name']}\n"
                static_context += f"site_city: {row['site_city']}\n"
                static_context += f"site_state: {row['site_state']}\n"
                static_context += f"action_taken: {row['action_taken']}\n"
                static_context += f"published_date: {row['published_date']}\n"
                static_context += f"channel: {row['channel']}\n"
                static_context += f"dismissed_reasons: {row['dismissed_reasons']}\n"
                static_context += f"alert_program_name: {row['alert_program_name']}\n"
                static_context += f"product_brand_name: {row['product_brand_name']}\n"
                static_context += f"reason_text: {row['reason_text']}\n"
                static_context += "</nba_suggestion>\n"
        else:
            static_context += "No NBA suggestions found at site level\n"
        static_context += f"</last_{last_n_days}_day_nba_suggestions_at_site_level>"
        return static_context
    except Exception as e:
        logger.error(f"Error while getting NBA static context: {e}")
        return None


if __name__ == "__main__":
    static_context = get_nba_static_context(
        "cbridgem", Path("./data/structured/processed/filtered/cbridgem/data")
    )
    print(static_context)
