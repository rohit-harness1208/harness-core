"""Copied from ``tests/unit/tools/test_get_site_info.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

src_path = Path(__file__).parent.parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

from control_plane.agent.tools.unused.get_site_info import (
    SiteInfo,
    format_sales_section,
    fuzzy_match_site_names,
    get_site_info,
)


# Fixture to use only asyncio backend for anyio tests
@pytest.fixture
def anyio_backend():
    return "asyncio"


# ==================== Test Fixtures ====================


@pytest.fixture
def sample_dim_site():
    """Fixture for sample dim_site DataFrame"""
    return pd.DataFrame(
        {
            "site_mdm_id": [1001, 1002, 1003, 1004],
            "site_name": [
                "Cedars Sinai Medical Center",
                "UCLA Medical Center",
                "Stanford Hospital",
                "Mayo Clinic",
            ],
            "site_address": [
                "8700 Beverly Blvd",
                "757 Westwood Plaza",
                "300 Pasteur Dr",
                "200 First St SW",
            ],
            "site_city": ["Los Angeles", "Los Angeles", "Stanford", "Rochester"],
            "site_state": ["CA", "CA", "CA", "MN"],
        }
    )


@pytest.fixture
def sample_dim_hcp():
    """Fixture for sample dim_hcp DataFrame"""
    return pd.DataFrame(
        {
            "hcp_mdm_id": [2001, 2002, 2003],
            "hcp_name": ["Dr. John Smith", "Dr. Jane Doe", "Dr. Bob Johnson"],
            "site_mdm_id": [1001, 1001, 1002],
            "specialty": ["Oncology", "Cardiology", "Oncology"],
        }
    )


@pytest.fixture
def sample_fact_hcp_interactions():
    """Fixture for sample fact_hcp_interactions DataFrame"""
    return pd.DataFrame(
        {
            "mdm_id": [2001, 2001, 2002, 2003],
            "crm_call_datetime": [
                "2024-01-15",
                "2024-01-10",
                "2024-01-12",
                "2024-01-08",
            ],
            "interaction_type": ["Visit", "Call", "Email", "Visit"],
            "notes": ["Discussed treatment", "Follow-up", "Sent info", "Initial visit"],
        }
    )


@pytest.fixture
def sample_fact_sales():
    """Fixture for sample fact_sales DataFrame"""
    return pd.DataFrame(
        {
            "site_mdm_id": [1001, 1001, 1001, 1001, 1002, 1002],
            "date_year_month": [202401, 202401, 202312, 202312, 202401, 202401],
            "product_brand_name": [
                "GAZYVA",
                "RITUXAN",
                "GAZYVA",
                "BENLYSTA",
                "GAZYVA",
                "METHOTREXATE",
            ],
            "product_qty": [10, 15, 8, 5, 12, 20],
            "monthly_product_share": [0.25, 0.375, 0.20, 0.125, 0.30, 0.70],
            "monthly_adv_therapy_share": [0.4, 0.6, 0.35, 0.25, 0.5, None],
        }
    )


@pytest.fixture
def mock_data_path(
    tmp_path,
    sample_dim_site,
    sample_dim_hcp,
    sample_fact_hcp_interactions,
    sample_fact_sales,
):
    """Fixture to create mock data files"""
    data_dir = tmp_path / "user_data"
    data_dir.mkdir(exist_ok=True)

    sample_dim_site.to_csv(data_dir / "dim_site.csv", index=False)
    sample_dim_hcp.to_csv(data_dir / "dim_hcp.csv", index=False)
    sample_fact_hcp_interactions.to_csv(
        data_dir / "fact_hcp_interactions.csv", index=False
    )
    sample_fact_sales.to_csv(data_dir / "fact_sales.csv", index=False)

    return data_dir


# ==================== Tests for fuzzy_match_site_names ====================


def test_fuzzy_match_site_names_exact_match(sample_dim_site):
    """Test fuzzy matching with exact substring match"""
    # Arrange
    site_names = ["Cedars"]

    # Act
    result = fuzzy_match_site_names(site_names, sample_dim_site, top_n=3)

    # Assert
    assert len(result) > 0
    assert "1001" in result  # Cedars Sinai Medical Center


def test_fuzzy_match_site_names_fuzzy_match(sample_dim_site):
    """Test fuzzy matching when no exact match exists"""
    # Arrange
    site_names = ["Cedars Sini"]  # Misspelled

    # Act
    result = fuzzy_match_site_names(site_names, sample_dim_site, top_n=3)

    # Assert
    assert len(result) > 0
    assert "1001" in result  # Should still match Cedars Sinai


def test_fuzzy_match_site_names_multiple_names(sample_dim_site):
    """Test fuzzy matching with multiple site names"""
    # Arrange
    site_names = ["Cedars", "UCLA"]

    # Act
    result = fuzzy_match_site_names(site_names, sample_dim_site, top_n=2)

    # Assert
    assert len(result) >= 2
    assert "1001" in result  # Cedars Sinai
    assert "1002" in result  # UCLA


def test_fuzzy_match_site_names_no_match(sample_dim_site):
    """Test fuzzy matching when no good matches exist"""
    # Arrange
    site_names = ["Nonexistent Hospital XYZ"]

    # Act
    result = fuzzy_match_site_names(site_names, sample_dim_site, top_n=3)

    # Assert
    # Should still return fuzzy matches even if score is low
    assert isinstance(result, list)


def test_fuzzy_match_site_names_case_insensitive(sample_dim_site):
    """Test that matching is case-insensitive"""
    # Arrange
    site_names = ["CEDARS SINAI"]

    # Act
    result = fuzzy_match_site_names(site_names, sample_dim_site, top_n=3)

    # Assert
    assert len(result) > 0
    assert "1001" in result


def test_fuzzy_match_site_names_with_na_values():
    """Test fuzzy matching handles NA values in site names"""
    # Arrange
    df_with_na = pd.DataFrame(
        {
            "site_mdm_id": [1001, 1002, 1003],
            "site_name": ["Cedars Sinai", None, "UCLA Medical"],
        }
    )
    site_names = ["Cedars"]

    # Act
    result = fuzzy_match_site_names(site_names, df_with_na, top_n=2)

    # Assert
    assert len(result) > 0
    assert "1001" in result


def test_fuzzy_match_site_names_empty_input(sample_dim_site):
    """Test fuzzy matching with empty input list"""
    # Arrange
    site_names = []

    # Act
    result = fuzzy_match_site_names(site_names, sample_dim_site, top_n=3)

    # Assert
    assert result == []


def test_fuzzy_match_site_names_custom_top_n(sample_dim_site):
    """Test fuzzy matching with custom top_n parameter"""
    # Arrange
    site_names = ["Medical"]  # Should match multiple sites

    # Act
    result_top1 = fuzzy_match_site_names(site_names, sample_dim_site, top_n=1)
    result_top5 = fuzzy_match_site_names(site_names, sample_dim_site, top_n=5)

    # Assert
    assert len(result_top1) <= 1
    assert len(result_top5) >= len(result_top1)


# ==================== Tests for format_sales_section ====================


def test_format_sales_section_with_data(sample_fact_sales):
    """Test formatting sales section with valid data"""
    # Arrange
    recent_months = [202401]
    site_sales = sample_fact_sales[sample_fact_sales["site_mdm_id"] == 1001]

    # Act
    result = format_sales_section(site_sales, recent_months)

    # Assert
    assert "<sales_data_recent_months>" in result
    assert "</sales_data_recent_months>" in result
    assert "GAZYVA" in result
    assert "RITUXAN" in result
    assert "<advanced_therapies>" in result


def test_format_sales_section_empty_dataframe():
    """Test formatting sales section with empty DataFrame"""
    # Arrange
    empty_df = pd.DataFrame()
    recent_months = [202401]

    # Act
    result = format_sales_section(empty_df, recent_months)

    # Assert
    assert "No sales data available" in result


def test_format_sales_section_empty_months():
    """Test formatting sales section with empty months list"""
    # Arrange
    site_sales = pd.DataFrame(
        {
            "date_year_month": [202401],
            "product_brand_name": ["GAZYVA"],
            "product_qty": [10],
            "monthly_product_share": [0.5],
            "monthly_adv_therapy_share": [0.8],
        }
    )
    recent_months = []

    # Act
    result = format_sales_section(site_sales, recent_months)

    # Assert
    assert "No sales data available" in result


def test_format_sales_section_advanced_therapies(sample_fact_sales):
    """Test that advanced therapies are correctly formatted"""
    # Arrange
    recent_months = [202401]
    site_sales = sample_fact_sales[sample_fact_sales["site_mdm_id"] == 1001]

    # Act
    result = format_sales_section(site_sales, recent_months)

    # Assert
    assert "<advanced_therapies>" in result
    assert "GAZYVA" in result
    assert "RITUXAN" in result
    assert "<adv_therapy_share>" in result


def test_format_sales_section_standard_therapies(sample_fact_sales):
    """Test that standard therapies are correctly formatted"""
    # Arrange
    recent_months = [202401]
    site_sales = sample_fact_sales[sample_fact_sales["site_mdm_id"] == 1002]

    # Act
    result = format_sales_section(site_sales, recent_months)

    # Assert
    assert "<standard_therapies>" in result
    assert "METHOTREXATE" in result


def test_format_sales_section_month_formatting():
    """Test that month formatting is correct"""
    # Arrange
    site_sales = pd.DataFrame(
        {
            "date_year_month": [202408],
            "product_brand_name": ["GAZYVA"],
            "product_qty": [10],
            "monthly_product_share": [0.5],
            "monthly_adv_therapy_share": [0.8],
        }
    )
    recent_months = [202408]

    # Act
    result = format_sales_section(site_sales, recent_months)

    # Assert
    assert "August 2024" in result
    assert "(202408)" in result


def test_format_sales_section_na_adv_therapy_share():
    """Test handling of NA values in adv_therapy_share"""
    # Arrange
    site_sales = pd.DataFrame(
        {
            "date_year_month": [202401],
            "product_brand_name": ["GAZYVA"],
            "product_qty": [10],
            "monthly_product_share": [0.5],
            "monthly_adv_therapy_share": [None],
        }
    )
    recent_months = [202401]

    # Act
    result = format_sales_section(site_sales, recent_months)

    # Assert
    assert "N/A" in result


def test_format_sales_section_multiple_months(sample_fact_sales):
    """Test formatting with multiple months"""
    # Arrange
    recent_months = [202401, 202312]
    site_sales = sample_fact_sales[sample_fact_sales["site_mdm_id"] == 1001]

    # Act
    result = format_sales_section(site_sales, recent_months)

    # Assert
    assert "<months_included>2</months_included>" in result
    assert "<month_202401>" in result
    assert "<month_202312>" in result


def test_format_sales_section_month_with_no_data():
    """Test formatting when a month has no data (line 133)"""
    # Arrange
    site_sales = pd.DataFrame(
        {
            "date_year_month": [202401],
            "product_brand_name": ["GAZYVA"],
            "product_qty": [10],
            "monthly_product_share": [0.5],
            "monthly_adv_therapy_share": [0.8],
        }
    )
    # Request months including one not in data
    recent_months = [202401, 202402]

    # Act
    result = format_sales_section(site_sales, recent_months)

    # Assert
    assert "<month_202401>" in result
    # Month 202402 should be skipped (line 133)
    assert "<month_202402>" not in result


def test_format_sales_section_sorted_months():
    """Test that months are sorted in reverse order (most recent first)"""
    # Arrange
    site_sales = pd.DataFrame(
        {
            "date_year_month": [202401, 202312, 202311],
            "product_brand_name": ["GAZYVA", "GAZYVA", "GAZYVA"],
            "product_qty": [10, 8, 5],
            "monthly_product_share": [0.5, 0.4, 0.3],
            "monthly_adv_therapy_share": [0.8, 0.7, 0.6],
        }
    )
    recent_months = [202401, 202312, 202311]

    # Act
    result = format_sales_section(site_sales, recent_months)

    # Assert
    # Check that 202401 appears before 202312
    pos_202401 = result.find("<month_202401>")
    pos_202312 = result.find("<month_202312>")
    assert pos_202401 < pos_202312


# ==================== Tests for get_site_info ====================


@pytest.mark.anyio
async def test_gene_get_site_info_msl_excludes_commercial_site_columns():
    gene_get_site_info = importlib.import_module(
        "libs.tenant_configs.gene.workflow_tools.tools.get_site_info"
    )
    dim_site = pd.DataFrame(
        {
            "site_mdm_id": ["1001"],
            "site_name": ["Cedars Sinai Medical Center"],
            "site_type": ["Academic"],
            "account_priority": ["P1"],
            "genentech_discount_program_eligible_flag": ["Y"],
            "actemra_target_flag": ["Y"],
            "actemra_iv_sc_sales_2h25": [100],
        }
    )
    dim_hcp = pd.DataFrame(
        {
            "hcp_mdm_id": ["2001"],
            "hcp_name": ["Dr. John Smith"],
            "site_mdm_id": ["1001"],
        }
    )
    interactions = pd.DataFrame(
        {
            "mdm_id": ["2001"],
            "crm_call_datetime": ["2026-01-01"],
            "crm_call_topic": ["Evidence"],
        }
    )

    with (
        patch.object(gene_get_site_info, "get_site_dataframe", return_value=dim_site),
        patch.object(gene_get_site_info, "get_hcp_dataframe", return_value=dim_hcp),
        patch.object(
            gene_get_site_info, "get_interactions_dataframe", return_value=interactions
        ),
        patch.object(
            gene_get_site_info, "get_sales_dataframe", return_value=pd.DataFrame()
        ) as mock_sales,
    ):
        result = await gene_get_site_info.get_site_info.ainvoke(
            {
                "user_id": "test_user",
                "persona": "msl",
                "site_mdm_ids": ["1001"],
                "include_sales": True,
            }
        )

    assert "Cedars Sinai Medical Center" in result["context"]
    assert "site_type" in result["context"]
    assert "account_priority" not in result["context"]
    assert "genentech_discount_program_eligible_flag" not in result["context"]
    assert "actemra_target_flag" not in result["context"]
    assert "actemra_iv_sc_sales_2h25" not in result["context"]
    assert "<actemra_site_metrics>" not in result["context"]
    assert "sales_data_recent_months" not in result["context"]
    mock_sales.assert_not_called()


@pytest.mark.anyio
async def test_get_site_info_with_mdm_ids(mock_data_path):
    """Test get_site_info with site MDM IDs"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {"user_id": "test_user", "site_mdm_ids": ["1001"], "include_sales": False}
        )

        # Assert
        assert "context" in result
        assert "extra_kwargs" in result
        assert "Cedars Sinai Medical Center" in result["context"]
        assert result["extra_kwargs"]["tool_display_name"] == "Get Site Info"


@pytest.mark.anyio
async def test_get_site_info_with_site_names(mock_data_path):
    """Test get_site_info with site names (fuzzy matching)"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {"user_id": "test_user", "site_names": ["Cedars"], "include_sales": False}
        )

        # Assert
        assert "context" in result
        assert "Cedars Sinai Medical Center" in result["context"]


@pytest.mark.anyio
async def test_get_site_info_with_both_mdm_ids_and_names(mock_data_path):
    """Test get_site_info with both MDM IDs and site names"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {
                "user_id": "test_user",
                "site_mdm_ids": ["1001"],
                "site_names": ["UCLA"],
                "include_sales": False,
            }
        )

        # Assert
        assert "context" in result
        assert "Cedars Sinai Medical Center" in result["context"]
        assert "UCLA Medical Center" in result["context"]


@pytest.mark.anyio
async def test_get_site_info_no_inputs(mock_data_path):
    """Test get_site_info with no MDM IDs or site names"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke({"user_id": "test_user"})

        # Assert
        assert "context" in result
        assert "No site MDM IDs or names provided" in result["context"]


@pytest.mark.anyio
async def test_get_site_info_with_sales_data(mock_data_path):
    """Test get_site_info includes sales data when requested"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {
                "user_id": "test_user",
                "site_mdm_ids": ["1001"],
                "include_sales": True,
                "sales_months": 2,
            }
        )

        # Assert
        assert "context" in result
        assert "sales_data_recent_months" in result["context"]


@pytest.mark.anyio
async def test_get_site_info_without_sales_data(mock_data_path):
    """Test get_site_info excludes sales data when not requested"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {"user_id": "test_user", "site_mdm_ids": ["1001"], "include_sales": False}
        )

        # Assert
        assert "context" in result
        assert "sales_data_recent_months" not in result["context"]


@pytest.mark.anyio
async def test_get_site_info_missing_sales_file(mock_data_path):
    """Test get_site_info handles missing sales file gracefully"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path
        # Remove sales file
        (mock_data_path / "fact_sales.csv").unlink()

        # Act
        result = await get_site_info.ainvoke(
            {"user_id": "test_user", "site_mdm_ids": ["1001"], "include_sales": True}
        )

        # Assert
        assert "context" in result
        assert "sales_data_recent_months" not in result["context"]


@pytest.mark.anyio
async def test_get_site_info_with_hcp_interactions(mock_data_path):
    """Test get_site_info includes HCP interactions"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {"user_id": "test_user", "site_mdm_ids": ["1001"], "include_sales": False}
        )

        # Assert
        assert "context" in result
        assert "<interactions>" in result["context"]
        assert "Dr. John Smith" in result["context"]


@pytest.mark.anyio
async def test_get_site_info_no_hcps_at_site(mock_data_path):
    """Test get_site_info when no HCPs at site"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {"user_id": "test_user", "site_mdm_ids": ["1003"], "include_sales": False}
        )

        # Assert
        assert "context" in result
        assert "No HCPs found at this site" in result["context"]


@pytest.mark.anyio
async def test_get_site_info_no_interactions_for_hcps(mock_data_path):
    """Test get_site_info when HCPs exist but no interactions"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path
        # Remove interactions file
        pd.DataFrame(
            {"mdm_id": [], "crm_call_datetime": [], "interaction_type": [], "notes": []}
        ).to_csv(mock_data_path / "fact_hcp_interactions.csv", index=False)

        # Act
        result = await get_site_info.ainvoke(
            {"user_id": "test_user", "site_mdm_ids": ["1001"], "include_sales": False}
        )

        # Assert
        assert "context" in result
        assert "No interactions found" in result["context"]


@pytest.mark.anyio
async def test_get_site_info_invalid_mdm_id(mock_data_path):
    """Test get_site_info with invalid MDM ID"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {"user_id": "test_user", "site_mdm_ids": ["9999"], "include_sales": False}
        )

        # Assert
        assert "context" in result
        assert "No sites found" in result["context"]


@pytest.mark.anyio
async def test_get_site_info_multiple_sites(mock_data_path):
    """Test get_site_info with multiple sites"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {
                "user_id": "test_user",
                "site_mdm_ids": ["1001", "1002"],
                "include_sales": False,
            }
        )

        # Assert
        assert "context" in result
        assert "Cedars Sinai Medical Center" in result["context"]
        assert "UCLA Medical Center" in result["context"]
        assert "(and 1 more)" in result["extra_kwargs"]["tool_details"].name


@pytest.mark.anyio
async def test_get_site_info_removes_duplicate_mdm_ids(mock_data_path):
    """Test that duplicate MDM IDs are removed"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {
                "user_id": "test_user",
                "site_mdm_ids": ["1001", "1001", "1001"],
                "include_sales": False,
            }
        )

        # Assert
        assert "context" in result
        # Should only include site info once
        assert result["context"].count("<site_info_1001>") == 1


@pytest.mark.anyio
async def test_get_site_info_tool_details_single_site(mock_data_path):
    """Test tool details for single site"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {"user_id": "test_user", "site_mdm_ids": ["1001"], "include_sales": False}
        )

        # Assert
        tool_details = result["extra_kwargs"]["tool_details"]
        assert isinstance(tool_details, SiteInfo)
        assert tool_details.name == "Cedars Sinai Medical Center"


@pytest.mark.anyio
async def test_get_site_info_sales_exception_handling(mock_data_path):
    """Test get_site_info handles sales data loading exceptions"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Corrupt the sales file to cause an exception
        with open(mock_data_path / "fact_sales.csv", "w") as f:
            f.write("invalid,csv,data\n")

        # Act
        result = await get_site_info.ainvoke(
            {
                "user_id": "test_user",
                "site_mdm_ids": ["1001"],
                "include_sales": True,
            }
        )

        # Assert
        assert "context" in result
        # Should continue without sales data
        assert "Cedars Sinai Medical Center" in result["context"]


@pytest.mark.anyio
async def test_get_site_info_interaction_limit(mock_data_path):
    """Test that interactions are limited to 10 most recent"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Create more than 10 interactions
        many_interactions = pd.DataFrame(
            {
                "mdm_id": [2001] * 15,
                "crm_call_datetime": [f"2024-01-{i:02d}" for i in range(1, 16)],
                "interaction_type": ["Visit"] * 15,
                "notes": ["Test"] * 15,
            }
        )
        many_interactions.to_csv(
            mock_data_path / "fact_hcp_interactions.csv", index=False
        )

        # Act
        result = await get_site_info.ainvoke(
            {"user_id": "test_user", "site_mdm_ids": ["1001"], "include_sales": False}
        )

        # Assert
        assert "context" in result
        assert "(showing 10 most recent out of 15 total)" in result["context"]


@pytest.mark.anyio
async def test_get_site_info_custom_sales_months(mock_data_path):
    """Test get_site_info with custom sales_months parameter"""
    # Arrange
    with patch(
        "control_plane.agent.tools.unused.get_site_info.sync_user_data"
    ) as mock_sync:
        mock_sync.return_value = mock_data_path

        # Act
        result = await get_site_info.ainvoke(
            {
                "user_id": "test_user",
                "site_mdm_ids": ["1001"],
                "include_sales": True,
                "sales_months": 1,
            }
        )

        # Assert
        assert "context" in result
        assert "<months_included>1</months_included>" in result["context"]


# ==================== Tests for SiteInfo Model ====================


def test_site_info_model_creation():
    """Test SiteInfo model can be created"""
    # Act
    site_info = SiteInfo(name="Test Hospital")

    # Assert
    assert site_info.name == "Test Hospital"


def test_fuzzy_match_site_names_no_results_from_fuzzy(sample_dim_site):
    """Test fuzzy matching warning when no matches found (line 105)"""
    # Arrange - use a completely different name
    site_names = ["NonExistentHospitalXYZABC123"]

    # Mock the fuzzy matching to return empty results
    with patch(
        "control_plane.agent.tools.unused.get_site_info.process.extract"
    ) as mock_extract:
        mock_extract.return_value = []  # No results

        # Act
        result = fuzzy_match_site_names(site_names, sample_dim_site, top_n=3)

        # Assert
        assert isinstance(result, list)
        # Should log warning for line 105


def test_site_info_model_serialization():
    """Test SiteInfo model serialization"""
    # Arrange
    site_info = SiteInfo(name="Test Hospital")

    # Act
    data = site_info.model_dump()

    # Assert
    assert isinstance(data, dict)
    assert data["name"] == "Test Hospital"
