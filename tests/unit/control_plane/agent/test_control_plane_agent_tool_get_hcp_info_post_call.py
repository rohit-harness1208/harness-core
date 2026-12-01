"""Copied from ``tests/unit/tools/test_get_hcp_info_post_call.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

src_path = Path(__file__).parent.parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

from control_plane.agent.tools.unused.get_hcp_info_post_call import (
    HCPInfo,
    fuzzy_match_hcp_names,
    get_hcp_info_post_call,
)

# ==================== Test Fixtures ====================


@pytest.fixture
def sample_dim_hcp_df():
    """Fixture for sample HCP DataFrame"""
    return pd.DataFrame(
        {
            "hcp_mdm_id": [233814, 445566, 778899, 112233],
            "hcp_name": [
                "Dr. John Smith",
                "Dr. Jane Doe",
                "Dr. Jennifer Seymour",
                "Dr. Robert Johnson",
            ],
            "primary_phyn_spcl_desc": [
                "Cardiology",
                "Oncology",
                "Neurology",
                "Pediatrics",
            ],
            "hcp_city": ["New York", "Los Angeles", "Chicago", "Houston"],
            "hcp_state": ["NY", "CA", "IL", "TX"],
            "hcp_zip": ["10001", "90001", "60601", "77001"],
            "site_name": [
                "NYC Medical Center",
                "LA Health Center",
                "Chicago Hospital",
                "Houston Clinic",
            ],
            "site_city": ["New York", "Los Angeles", "Chicago", "Houston"],
            "site_state": ["NY", "CA", "IL", "TX"],
            "site_mdm_id": [100001, 100002, 100003, 100004],
            "corp_mdm_id": [200001, 200002, 200003, 200004],
        }
    )


@pytest.fixture
def sample_data_path(tmp_path):
    """Fixture to create a temporary data directory with CSV file"""
    data_dir = tmp_path / "user_data"
    data_dir.mkdir()

    # Create sample CSV
    sample_df = pd.DataFrame(
        {
            "hcp_mdm_id": [233814, 445566],
            "hcp_name": ["Dr. John Smith", "Dr. Jane Doe"],
            "primary_phyn_spcl_desc": ["Cardiology", "Oncology"],
            "hcp_city": ["New York", "Los Angeles"],
            "hcp_state": ["NY", "CA"],
            "hcp_zip": ["10001", "90001"],
            "site_name": ["NYC Medical Center", "LA Health Center"],
            "site_city": ["New York", "Los Angeles"],
            "site_state": ["NY", "CA"],
            "site_mdm_id": [100001, 100002],
            "corp_mdm_id": [200001, 200002],
        }
    )

    csv_path = data_dir / "dim_hcp.csv"
    sample_df.to_csv(csv_path, index=False)

    return data_dir


# ==================== Test Cases for fuzzy_match_hcp_names ====================


class TestFuzzyMatchHCPNames:
    """Test suite for fuzzy_match_hcp_names function"""

    def test_exact_match_single_name(self, sample_dim_hcp_df):
        """Test exact match for a single HCP name"""
        hcp_names = ["Dr. John Smith"]

        result = fuzzy_match_hcp_names(hcp_names, sample_dim_hcp_df)

        assert len(result) == 1
        assert "233814" in result
        print("✅ Exact match single name")

    def test_exact_match_case_insensitive(self, sample_dim_hcp_df):
        """Test that exact matching is case-insensitive"""
        hcp_names = ["dr. john smith"]  # lowercase

        result = fuzzy_match_hcp_names(hcp_names, sample_dim_hcp_df)

        assert len(result) == 1
        assert "233814" in result
        print("✅ Exact match case insensitive")

    def test_exact_substring_match(self, sample_dim_hcp_df):
        """Test exact substring matching"""
        hcp_names = ["John Smith"]  # partial name

        result = fuzzy_match_hcp_names(hcp_names, sample_dim_hcp_df)

        assert len(result) >= 1
        assert "233814" in result
        print("✅ Exact substring match")

    def test_fuzzy_match_similar_name(self, sample_dim_hcp_df):
        """Test fuzzy matching for similar but not exact name"""
        hcp_names = ["Jon Smyth"]  # misspelled

        result = fuzzy_match_hcp_names(hcp_names, sample_dim_hcp_df, top_n=1)

        assert len(result) >= 1
        # Should fuzzy match to "Dr. John Smith"
        assert "233814" in result
        print("✅ Fuzzy match similar name")

    def test_multiple_names(self, sample_dim_hcp_df):
        """Test matching multiple HCP names"""
        hcp_names = ["Dr. John Smith", "Dr. Jane Doe"]

        result = fuzzy_match_hcp_names(hcp_names, sample_dim_hcp_df)

        assert len(result) >= 2
        assert "233814" in result
        assert "445566" in result
        print("✅ Multiple names match")

    def test_top_n_parameter(self, sample_dim_hcp_df):
        """Test that top_n parameter limits results per name"""
        hcp_names = ["Dr"]  # very generic, should match multiple

        result = fuzzy_match_hcp_names(hcp_names, sample_dim_hcp_df, top_n=2)

        # Should return at most 2 matches for this single search term
        assert len(result) == 2
        print("✅ Top N parameter works")

    def test_no_matches_found(self, sample_dim_hcp_df):
        """Test when no reasonable matches are found"""
        hcp_names = ["Completely Unknown Person XYZ"]

        result = fuzzy_match_hcp_names(hcp_names, sample_dim_hcp_df, top_n=3)

        # Should still return something due to fuzzy matching, but with low scores
        assert isinstance(result, list)
        print("✅ No matches handled")

    def test_empty_name_list(self, sample_dim_hcp_df):
        """Test with empty name list"""
        hcp_names = []

        result = fuzzy_match_hcp_names(hcp_names, sample_dim_hcp_df)

        assert result == []
        print("✅ Empty name list handled")

    def test_dataframe_with_null_names(self):
        """Test handling of DataFrame with null HCP names"""
        df_with_nulls = pd.DataFrame(
            {
                "hcp_mdm_id": [1, 2, 3],
                "hcp_name": ["Dr. Valid Name", None, "Dr. Another Name"],
            }
        )

        hcp_names = ["Valid"]

        result = fuzzy_match_hcp_names(hcp_names, df_with_nulls)

        # Should skip null entries and still match
        assert "1" in result
        print("✅ Null names handled")

    def test_whitespace_handling(self, sample_dim_hcp_df):
        """Test that whitespace is properly handled"""
        hcp_names = ["  Dr. John Smith  "]  # extra whitespace

        result = fuzzy_match_hcp_names(hcp_names, sample_dim_hcp_df)

        assert "233814" in result
        print("✅ Whitespace handled")


# ==================== Test Cases for get_hcp_info_post_call ====================


class TestGetHCPInfoPostCall:
    """Test suite for get_hcp_info_post_call async tool"""

    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.sync_user_data")
    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.pd.read_csv")
    def test_get_hcp_info_with_mdm_ids_success(
        self, mock_read_csv, mock_sync_user_data, sample_dim_hcp_df, sample_data_path
    ):
        """Test successful retrieval with HCP MDM IDs"""
        # Arrange
        mock_sync_user_data.return_value = sample_data_path
        mock_read_csv.return_value = sample_dim_hcp_df

        user_id = "test_user"
        hcp_mdm_ids = ["233814"]

        async def run_test():
            # Act
            result = await get_hcp_info_post_call.ainvoke(
                {"user_id": user_id, "hcp_mdm_ids": hcp_mdm_ids}
            )

            # Assert
            assert "context" in result
            assert "extra_kwargs" in result
            assert "hcp_info_233814" in result["context"]
            assert "Dr. John Smith" in result["context"]
            assert (
                result["extra_kwargs"]["tool_display_name"]
                == "Get HCP Info for Post Call"
            )
            assert isinstance(result["extra_kwargs"]["tool_details"], HCPInfo)
            assert result["extra_kwargs"]["tool_details"].name == "Dr. John Smith"

            mock_sync_user_data.assert_called_once_with(user_id)

            print("✅ Get HCP info with MDM IDs success")

        asyncio.run(run_test())

    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.sync_user_data")
    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.pd.read_csv")
    def test_get_hcp_info_with_names_success(
        self, mock_read_csv, mock_sync_user_data, sample_dim_hcp_df, sample_data_path
    ):
        """Test successful retrieval with HCP names (fuzzy matching)"""
        # Arrange
        mock_sync_user_data.return_value = sample_data_path
        mock_read_csv.return_value = sample_dim_hcp_df

        user_id = "test_user"
        hcp_names = ["John Smith"]

        async def run_test():
            # Act
            result = await get_hcp_info_post_call.ainvoke(
                {"user_id": user_id, "hcp_names": hcp_names}
            )

            # Assert
            assert "context" in result
            assert "hcp_info_233814" in result["context"]
            assert "Dr. John Smith" in result["context"]

            print("✅ Get HCP info with names success")

        asyncio.run(run_test())

    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.sync_user_data")
    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.pd.read_csv")
    def test_get_hcp_info_with_both_ids_and_names(
        self, mock_read_csv, mock_sync_user_data, sample_dim_hcp_df, sample_data_path
    ):
        """Test retrieval with both MDM IDs and names"""
        # Arrange
        mock_sync_user_data.return_value = sample_data_path
        mock_read_csv.return_value = sample_dim_hcp_df

        user_id = "test_user"
        hcp_mdm_ids = ["233814"]
        hcp_names = ["Jane Doe"]

        async def run_test():
            # Act
            result = await get_hcp_info_post_call.ainvoke(
                {"user_id": user_id, "hcp_mdm_ids": hcp_mdm_ids, "hcp_names": hcp_names}
            )

            # Assert
            assert "context" in result
            assert "hcp_info_233814" in result["context"]
            assert "hcp_info_445566" in result["context"]
            assert "Dr. John Smith" in result["context"]
            assert "Dr. Jane Doe" in result["context"]

            print("✅ Get HCP info with both IDs and names")

        asyncio.run(run_test())

    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.sync_user_data")
    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.pd.read_csv")
    def test_get_hcp_info_multiple_hcps(
        self, mock_read_csv, mock_sync_user_data, sample_dim_hcp_df, sample_data_path
    ):
        """Test retrieval with multiple HCPs shows count in tool details"""
        # Arrange
        mock_sync_user_data.return_value = sample_data_path
        mock_read_csv.return_value = sample_dim_hcp_df

        user_id = "test_user"
        hcp_mdm_ids = ["233814", "445566", "778899"]

        async def run_test():
            # Act
            result = await get_hcp_info_post_call.ainvoke(
                {"user_id": user_id, "hcp_mdm_ids": hcp_mdm_ids}
            )

            # Assert
            assert "context" in result
            assert "hcp_info_233814" in result["context"]
            assert "hcp_info_445566" in result["context"]
            assert "hcp_info_778899" in result["context"]

            # Should show count for multiple HCPs
            tool_details = result["extra_kwargs"]["tool_details"]
            assert "(and 2 more)" in tool_details.name

            print("✅ Multiple HCPs show count")

        asyncio.run(run_test())

    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.sync_user_data")
    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.pd.read_csv")
    def test_get_hcp_info_no_ids_or_names(
        self, mock_read_csv, mock_sync_user_data, sample_dim_hcp_df, sample_data_path
    ):
        """Test when no IDs or names are provided"""
        # Arrange
        mock_sync_user_data.return_value = sample_data_path
        mock_read_csv.return_value = sample_dim_hcp_df

        user_id = "test_user"

        async def run_test():
            # Act
            result = await get_hcp_info_post_call.ainvoke({"user_id": user_id})

            # Assert
            assert result["context"] == "No HCP MDM IDs or names provided"
            assert result["extra_kwargs"]["tool_details"] is None

            print("✅ No IDs or names handled")

        asyncio.run(run_test())

    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.sync_user_data")
    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.pd.read_csv")
    def test_get_hcp_info_invalid_mdm_id(
        self, mock_read_csv, mock_sync_user_data, sample_dim_hcp_df, sample_data_path
    ):
        """Test when invalid MDM ID is provided"""
        # Arrange
        mock_sync_user_data.return_value = sample_data_path
        mock_read_csv.return_value = sample_dim_hcp_df

        user_id = "test_user"
        hcp_mdm_ids = ["999999"]  # Non-existent ID

        async def run_test():
            # Act
            result = await get_hcp_info_post_call.ainvoke(
                {"user_id": user_id, "hcp_mdm_ids": hcp_mdm_ids}
            )

            # Assert
            assert "No HCPs found" in result["context"]
            assert result["extra_kwargs"]["tool_details"] is None

            print("✅ Invalid MDM ID handled")

        asyncio.run(run_test())

    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.sync_user_data")
    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.pd.read_csv")
    def test_get_hcp_info_duplicate_ids_removed(
        self, mock_read_csv, mock_sync_user_data, sample_dim_hcp_df, sample_data_path
    ):
        """Test that duplicate MDM IDs are removed"""
        # Arrange
        mock_sync_user_data.return_value = sample_data_path
        mock_read_csv.return_value = sample_dim_hcp_df

        user_id = "test_user"
        hcp_mdm_ids = ["233814", "233814", "233814"]  # Duplicates

        async def run_test():
            # Act
            result = await get_hcp_info_post_call.ainvoke(
                {"user_id": user_id, "hcp_mdm_ids": hcp_mdm_ids}
            )

            # Assert
            # Should only contain one instance of the HCP info (opening and closing tags = 2 occurrences)
            assert result["context"].count("hcp_info_233814") == 2
            assert result["context"].count("<hcp_info_233814>") == 1
            assert result["context"].count("</hcp_info_233814>") == 1

            print("✅ Duplicate IDs removed")

        asyncio.run(run_test())

    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.sync_user_data")
    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.pd.read_csv")
    def test_get_hcp_info_selected_columns_only(
        self, mock_read_csv, mock_sync_user_data, sample_data_path
    ):
        """Test that only selected columns are included in output"""
        # Arrange
        df_with_extra_cols = pd.DataFrame(
            {
                "hcp_mdm_id": [233814],
                "hcp_name": ["Dr. John Smith"],
                "primary_phyn_spcl_desc": ["Cardiology"],
                "hcp_city": ["New York"],
                "hcp_state": ["NY"],
                "hcp_zip": ["10001"],
                "site_name": ["NYC Medical Center"],
                "site_city": ["New York"],
                "site_state": ["NY"],
                "site_mdm_id": [100001],
                "corp_mdm_id": [200001],
                "extra_column_1": ["Should not appear"],
                "extra_column_2": ["Also should not appear"],
            }
        )

        mock_sync_user_data.return_value = sample_data_path
        mock_read_csv.return_value = df_with_extra_cols

        user_id = "test_user"
        hcp_mdm_ids = ["233814"]

        async def run_test():
            # Act
            result = await get_hcp_info_post_call.ainvoke(
                {"user_id": user_id, "hcp_mdm_ids": hcp_mdm_ids}
            )

            # Assert
            context = result["context"]
            assert "extra_column_1" not in context
            assert "extra_column_2" not in context
            assert "hcp_name" in context
            assert "primary_phyn_spcl_desc" in context

            print("✅ Only selected columns included")

        asyncio.run(run_test())

    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.sync_user_data")
    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.pd.read_csv")
    def test_get_hcp_info_partial_success(
        self, mock_read_csv, mock_sync_user_data, sample_dim_hcp_df, sample_data_path
    ):
        """Test partial success when some IDs are valid and some are not"""
        # Arrange
        mock_sync_user_data.return_value = sample_data_path
        mock_read_csv.return_value = sample_dim_hcp_df

        user_id = "test_user"
        hcp_mdm_ids = ["233814", "999999", "445566"]  # Mix of valid and invalid

        async def run_test():
            # Act
            result = await get_hcp_info_post_call.ainvoke(
                {"user_id": user_id, "hcp_mdm_ids": hcp_mdm_ids}
            )

            # Assert
            assert "hcp_info_233814" in result["context"]
            assert "hcp_info_445566" in result["context"]
            assert "hcp_info_999999" not in result["context"]

            print("✅ Partial success handled")

        asyncio.run(run_test())

    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.sync_user_data")
    @patch("control_plane.agent.tools.unused.get_hcp_info_post_call.pd.read_csv")
    def test_get_hcp_info_fuzzy_match_returns_top_3(
        self, mock_read_csv, mock_sync_user_data, sample_dim_hcp_df, sample_data_path
    ):
        """Test that fuzzy matching returns top 3 matches per name by default"""
        # Arrange
        mock_sync_user_data.return_value = sample_data_path
        mock_read_csv.return_value = sample_dim_hcp_df

        user_id = "test_user"
        hcp_names = ["Dr"]  # Generic term that matches multiple

        async def run_test():
            # Act
            result = await get_hcp_info_post_call.ainvoke(
                {"user_id": user_id, "hcp_names": hcp_names}
            )

            # Assert
            # Should return info for at least 3 HCPs (top 3 matches)
            context = result["context"]
            hcp_info_count = context.count("<hcp_info_")
            assert hcp_info_count == 3

            print("✅ Fuzzy match returns top 3")

        asyncio.run(run_test())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
