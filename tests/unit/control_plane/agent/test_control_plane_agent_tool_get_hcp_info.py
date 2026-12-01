"""Copied from ``tests/unit/tools/test_get_hcp_info.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

import importlib
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

src_path = Path(__file__).parent.parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

import control_plane.agent.tools.unused.get_hcp_info as get_hcp_info
from control_plane.agent.tools.unused.get_hcp_info import (
    format_publications_section,
    fuzzy_match_hcp_names,
)
from control_plane.agent.tools.unused.get_hcp_info import (
    get_hcp_info as get_hcp_info_tool,
)


# Fixture to use only asyncio backend for anyio tests
@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_exact_substring_match_case_insensitive():
    dim = pd.DataFrame(
        {
            "hcp_mdm_id": [1, 2, 3],
            "hcp_name": ["Dr. Alice Johnson", "Dr. Bob Singh", "Alice Cooper"],
        }
    )

    result = fuzzy_match_hcp_names(["alice"], dim, top_n=3)

    assert set(result) == {"1", "3"}  # both rows contain "alice"


def test_exact_match_respects_top_n_limit():
    dim = pd.DataFrame(
        {
            "hcp_mdm_id": [10, 11, 12, 13],
            "hcp_name": [
                "Dr. John Smith",
                "John Smith Sr.",
                "Smith, John",
                "Dr. Smithson",
            ],
        }
    )

    result = fuzzy_match_hcp_names(["smith"], dim, top_n=2)

    assert len(result) == 2
    assert all(isinstance(x, str) for x in result)


def test_fallback_to_fuzzy_matching_when_no_exact(monkeypatch):
    dim = pd.DataFrame(
        {
            "hcp_mdm_id": [100, 101, 102],
            "hcp_name": [
                "Dr. Charles Xavier",
                "Dr. Charlotte Brown",
                "Dr. Charlie Chaplin",
            ],
        }
    )

    def fake_extract(query, choices, scorer, limit):
        return [("dr. charlie chaplin", 92.0, 2)]

    monkeypatch.setattr(get_hcp_info.process, "extract", fake_extract)

    result = fuzzy_match_hcp_names(["charlie"], dim, top_n=1)

    assert result == ["102"]


def test_no_matches_returns_empty_list(monkeypatch):
    dim = pd.DataFrame(
        {
            "hcp_mdm_id": [1, 2],
            "hcp_name": ["A", "B"],
        }
    )

    monkeypatch.setattr(
        get_hcp_info.process, "extract", lambda query, choices, scorer, limit: []
    )

    result = fuzzy_match_hcp_names(["zzz"], dim)

    assert result == []


def test_dropna_on_hcp_name_and_behavior():
    dim = pd.DataFrame(
        {
            "hcp_mdm_id": [201, 202, 203],
            "hcp_name": ["Dr. Xavier", None, "Xavier Clinic"],
        }
    )

    result = fuzzy_match_hcp_names(["xavier"], dim)

    assert set(result) == {"201", "203"}


def test_multiple_inputs(monkeypatch):
    dim = pd.DataFrame(
        {
            "hcp_mdm_id": [301, 302],
            "hcp_name": ["Dr. Amy Adams", "Dr. Adam Amy"],
        }
    )

    def fake_extract(query, choices, scorer, limit):
        # Always return both matches
        return [(choices[0], 90.0, 0), (choices[1], 85.0, 1)][:limit]

    monkeypatch.setattr(get_hcp_info.process, "extract", fake_extract)

    results = fuzzy_match_hcp_names(["amy", "adamx"], dim, top_n=2)

    assert len(results) >= 1
    assert all(isinstance(x, str) for x in results)


# ==================== Tests for format_publications_section ====================


def test_format_publications_no_publications():
    """Test when HCP has no publications"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {"hcp_id": [456, 789], "pmid": [111, 222], "title": ["Paper 1", "Paper 2"]}
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=True,
    )

    assert result == "\n<publications>No publications found</publications>\n"


def test_format_publications_basic_structure():
    """Test basic publication section structure"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123, 123],
            "pmid": [111, 222],
            "title": ["Paper 1", "Paper 2"],
            "journal": ["Journal A", "Journal B"],
            "pub_date": ["2023-01-01", "2023-02-01"],
            "pub_url": ["http://url1.com", "http://url2.com"],
            "is_lupus_nephritis": [True, False],
            "is_nephrology": [True, True],
            "is_rheumatology": [False, True],
            "is_immunology": [False, False],
            "is_clinical_trial": [False, False],
            "total_coauthors": [5, 3],
        }
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=False,
    )

    assert "<publications>" in result
    assert "</publications>" in result
    assert "<summary>" in result
    assert "total_publications: 2" in result
    assert "ln_publications: 1" in result
    assert "<research_focus>" in result
    assert "<recent_publications" in result
    assert "pmid: 111" in result or "pmid: 222" in result


def test_build_publications_dataframe_from_db_passes_tenant_id(monkeypatch):
    captured = {}
    fake_repo = types.ModuleType("libs.database.hcp_structured_repository")
    gene_get_hcp_info = importlib.import_module(
        "libs.tenant_configs.gene.workflow_tools.tools.get_hcp_info"
    )

    def _fake_get_hcp_publications_by_source_id(source_hcp_id, tenant_id):
        captured["publications_lookup"] = (source_hcp_id, tenant_id)
        return []

    fake_repo.get_hcp_publications_by_source_id = (
        _fake_get_hcp_publications_by_source_id
    )

    monkeypatch.setitem(
        sys.modules, "libs.database.hcp_structured_repository", fake_repo
    )

    result = gene_get_hcp_info._build_publications_dataframe_from_db(
        "123", tenant_id="gene"
    )

    assert result.empty
    assert captured["publications_lookup"] == ("123", "gene")


def test_build_publications_dataframe_from_db_reconstructs_topic_flags(monkeypatch):
    fake_repo = types.ModuleType("libs.database.hcp_structured_repository")
    gene_get_hcp_info = importlib.import_module(
        "libs.tenant_configs.gene.workflow_tools.tools.get_hcp_info"
    )

    fake_repo.get_hcp_publications_by_source_id = lambda *_args, **_kwargs: [
        {
            "publication_id_external": "111",
            "publication_title": "Paper",
            "journal_name": "Journal",
            "publication_date": "2024-01-01",
            "topic": "LUPUS_NEPHRITIS, NEPHROLOGY",
            "is_clinical_trial": True,
        }
    ]

    monkeypatch.setitem(
        sys.modules, "libs.database.hcp_structured_repository", fake_repo
    )

    result = gene_get_hcp_info._build_publications_dataframe_from_db(
        "123", tenant_id="gene"
    )

    assert len(result) == 1
    assert bool(result.iloc[0]["is_lupus_nephritis"]) is True
    assert bool(result.iloc[0]["is_nephrology"]) is True
    assert bool(result.iloc[0]["is_rheumatology"]) is False
    assert bool(result.iloc[0]["is_immunology"]) is False


def test_format_publications_respects_limit():
    """Test that publications_limit is respected"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123] * 10,
            "pmid": list(range(100, 110)),
            "title": [f"Paper {i}" for i in range(10)],
            "pub_date": [f"2023-{i:02d}-01" for i in range(1, 11)],
            "is_lupus_nephritis": [False] * 10,
            "is_nephrology": [True] * 10,
            "is_rheumatology": [False] * 10,
            "is_immunology": [False] * 10,
            "is_clinical_trial": [False] * 10,
        }
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=3,
        include_collaborators=False,
    )

    assert 'limit="3"' in result
    # Should have pub_1, pub_2, pub_3 but not pub_4
    assert "<pub_1>" in result
    assert "<pub_2>" in result
    assert "<pub_3>" in result
    assert "<pub_4>" not in result


def test_format_publications_with_clinical_trials():
    """Test publications section with clinical trials"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123, 123],
            "pmid": [111, 222],
            "title": ["Trial Paper 1", "Regular Paper"],
            "pub_date": ["2023-01-01", "2023-02-01"],
            "is_lupus_nephritis": [False, False],
            "is_nephrology": [True, True],
            "is_rheumatology": [False, False],
            "is_immunology": [False, False],
            "is_clinical_trial": [True, False],
            "nct_id": ["NCT123456", None],
            "trial_sponsor": ["Pharma Inc", None],
            "trial_phase": ["Phase 3", None],
        }
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=False,
    )

    assert "<clinical_trial_involvement>" in result
    assert "total_trial_publications: 1" in result
    assert "NCT123456" in result
    assert "Pharma Inc" in result
    assert "Phase 3" in result


def test_format_publications_with_collaborators():
    """Test publications section with collaborators"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123, 123],
            "pmid": [111, 222],
            "title": ["Paper 1", "Paper 2"],
            "pub_date": ["2023-01-01", "2023-02-01"],
            "is_lupus_nephritis": [False, False],
            "is_nephrology": [True, True],
            "is_rheumatology": [False, False],
            "is_immunology": [False, False],
            "is_clinical_trial": [False, False],
            "matched_collaborator_names": [
                "Dr. John Doe; Dr. Jane Smith",
                "Dr. John Doe",
            ],
            "matched_collaborator_ids": ["456; 789", "456"],
        }
    )
    dim_hcp = pd.DataFrame(
        {
            "hcp_mdm_id": [123, 456, 789],
            "hcp_name": ["Dr. Test", "Dr. John Doe", "Dr. Jane Smith"],
            "site_name": ["Hospital A", "Hospital B", "Hospital C"],
            "primary_phyn_spcl_desc": ["Nephrology", "Rheumatology", "Immunology"],
        }
    )

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=True,
    )

    assert "<collaborators_in_territory>" in result
    assert "Dr. John Doe" in result
    assert "co_authored_papers: 2" in result  # Dr. John Doe appears twice
    assert "Dr. Jane Smith" in result
    assert "co_authored_papers: 1" in result  # Dr. Jane Smith appears once


def test_format_publications_without_collaborators():
    """Test that collaborators section is excluded when include_collaborators=False"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123],
            "pmid": [111],
            "title": ["Paper 1"],
            "pub_date": ["2023-01-01"],
            "is_lupus_nephritis": [False],
            "is_nephrology": [True],
            "is_rheumatology": [False],
            "is_immunology": [False],
            "is_clinical_trial": [False],
            "matched_collaborator_names": ["Dr. John Doe"],
            "matched_collaborator_ids": ["456"],
        }
    )
    dim_hcp = pd.DataFrame(
        {"hcp_mdm_id": [123, 456], "hcp_name": ["Dr. Test", "Dr. John Doe"]}
    )

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=False,
    )

    assert "<collaborators_in_territory>" not in result


# ==================== Tests for get_hcp_info ====================


@pytest.mark.anyio
async def test_get_hcp_info_with_mdm_ids(monkeypatch):
    """Test get_hcp_info with valid MDM IDs"""
    user_id = "test_user"

    # Mock data
    dim_hcp = pd.DataFrame(
        {
            "hcp_mdm_id": [123, 456],
            "hcp_name": ["Dr. Alice Smith", "Dr. Bob Jones"],
            "primary_phyn_spcl_desc": ["Nephrology", "Rheumatology"],
        }
    )

    fact_hcp_interactions = pd.DataFrame(
        {
            "mdm_id": [123],
            "interaction_date": ["2023-01-01"],
            "interaction_type": ["Email"],
        }
    )

    fact_nba = pd.DataFrame(
        {
            "mdm_id": [123],
            "published_date": ["2023-01-01"],
            "suggestion": ["Contact about new product"],
        }
    )

    mock_data_path = Path("/mock/path")

    # Mock sync_user_data
    def mock_sync_user_data(uid):
        return mock_data_path

    # Mock pd.read_csv
    def mock_read_csv(path):
        path_str = str(path)
        if "dim_hcp" in path_str:
            return dim_hcp
        elif "fact_hcp_interactions" in path_str:
            return fact_hcp_interactions
        elif "fact_nba" in path_str:
            return fact_nba
        elif "fact_hcp_publications" in path_str:
            return pd.DataFrame()
        return pd.DataFrame()

    monkeypatch.setattr(get_hcp_info, "sync_user_data", mock_sync_user_data)
    monkeypatch.setattr(pd, "read_csv", mock_read_csv)

    # Test with publications disabled
    result = await get_hcp_info_tool.ainvoke(
        {"user_id": user_id, "hcp_mdm_ids": ["123"], "include_publications": False}
    )

    assert result is not None
    assert "context" in result
    assert "Dr. Alice Smith" in result["context"]
    assert "<hcp_info_123>" in result["context"]
    assert result["extra_kwargs"]["tool_display_name"] == "Get HCP Info"


@pytest.mark.anyio
async def test_get_hcp_info_with_names(monkeypatch):
    """Test get_hcp_info with HCP names (fuzzy matching)"""
    user_id = "test_user"

    dim_hcp = pd.DataFrame(
        {
            "hcp_mdm_id": [123],
            "hcp_name": ["Dr. Alice Smith"],
            "primary_phyn_spcl_desc": ["Nephrology"],
        }
    )

    fact_hcp_interactions = pd.DataFrame(columns=["mdm_id"])
    fact_nba = pd.DataFrame(columns=["mdm_id", "published_date"])

    mock_data_path = Path("/mock/path")

    def mock_sync_user_data(uid):
        return mock_data_path

    def mock_read_csv(path):
        path_str = str(path)
        if "dim_hcp" in path_str:
            return dim_hcp
        elif "fact_hcp_interactions" in path_str:
            return fact_hcp_interactions
        elif "fact_nba" in path_str:
            return fact_nba
        return pd.DataFrame()

    monkeypatch.setattr(get_hcp_info, "sync_user_data", mock_sync_user_data)
    monkeypatch.setattr(pd, "read_csv", mock_read_csv)

    result = await get_hcp_info_tool.ainvoke(
        {"user_id": user_id, "hcp_names": ["alice"], "include_publications": False}
    )

    assert result is not None
    assert "context" in result
    assert "Dr. Alice Smith" in result["context"]


@pytest.mark.anyio
async def test_get_hcp_info_no_ids_or_names(monkeypatch):
    """Test get_hcp_info when neither IDs nor names are provided"""
    user_id = "test_user"

    mock_data_path = Path("/mock/path")

    def mock_sync_user_data(uid):
        return mock_data_path

    def mock_read_csv(path):
        return pd.DataFrame()

    monkeypatch.setattr(get_hcp_info, "sync_user_data", mock_sync_user_data)
    monkeypatch.setattr(pd, "read_csv", mock_read_csv)

    result = await get_hcp_info_tool.ainvoke(
        {"user_id": user_id, "include_publications": False}
    )

    assert result is not None
    assert "No HCP MDM IDs or names provided" in result["context"]


@pytest.mark.anyio
async def test_get_hcp_info_invalid_mdm_id(monkeypatch):
    """Test get_hcp_info with invalid MDM ID"""
    user_id = "test_user"

    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Alice Smith"]})

    fact_hcp_interactions = pd.DataFrame(columns=["mdm_id"])
    fact_nba = pd.DataFrame(columns=["mdm_id", "published_date"])

    mock_data_path = Path("/mock/path")

    def mock_sync_user_data(uid):
        return mock_data_path

    def mock_read_csv(path):
        path_str = str(path)
        if "dim_hcp" in path_str:
            return dim_hcp
        elif "fact_hcp_interactions" in path_str:
            return fact_hcp_interactions
        elif "fact_nba" in path_str:
            return fact_nba
        return pd.DataFrame()

    monkeypatch.setattr(get_hcp_info, "sync_user_data", mock_sync_user_data)
    monkeypatch.setattr(pd, "read_csv", mock_read_csv)

    result = await get_hcp_info_tool.ainvoke(
        {
            "user_id": user_id,
            "hcp_mdm_ids": ["999"],  # Non-existent ID
            "include_publications": False,
        }
    )

    assert result is not None
    assert "No HCPs found" in result["context"]


@pytest.mark.anyio
async def test_get_hcp_info_with_publications(monkeypatch):
    """Test get_hcp_info with publications enabled"""
    user_id = "test_user"

    dim_hcp = pd.DataFrame(
        {
            "hcp_mdm_id": [123],
            "hcp_name": ["Dr. Alice Smith"],
            "primary_phyn_spcl_desc": ["Nephrology"],
        }
    )

    fact_hcp_interactions = pd.DataFrame(columns=["mdm_id"])
    fact_nba = pd.DataFrame(columns=["mdm_id", "published_date"])

    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123],
            "pmid": [111],
            "title": ["Test Paper"],
            "pub_date": ["2023-01-01"],
            "is_lupus_nephritis": [True],
            "is_nephrology": [True],
            "is_rheumatology": [False],
            "is_immunology": [False],
            "is_clinical_trial": [False],
        }
    )

    mock_data_path = Path("/mock/path")

    def mock_sync_user_data(uid):
        return mock_data_path

    def mock_read_csv(path):
        path_str = str(path)
        if "dim_hcp" in path_str:
            return dim_hcp
        elif "fact_hcp_interactions" in path_str:
            return fact_hcp_interactions
        elif "fact_nba" in path_str:
            return fact_nba
        elif "fact_hcp_publications" in path_str:
            return fact_hcp_publications
        return pd.DataFrame()

    # Mock Path.exists to return True for publications file
    original_exists = Path.exists

    def mock_exists(self):
        if "fact_hcp_publications" in str(self):
            return True
        return original_exists(self)

    monkeypatch.setattr(get_hcp_info, "sync_user_data", mock_sync_user_data)
    monkeypatch.setattr(pd, "read_csv", mock_read_csv)
    monkeypatch.setattr(Path, "exists", mock_exists)

    result = await get_hcp_info_tool.ainvoke(
        {
            "user_id": user_id,
            "hcp_mdm_ids": ["123"],
            "include_publications": True,
            "publications_limit": 3,
        }
    )

    assert result is not None
    assert "context" in result
    assert "<publications>" in result["context"]
    assert "Test Paper" in result["context"]


@pytest.mark.anyio
async def test_get_hcp_info_multiple_hcps(monkeypatch):
    """Test get_hcp_info with multiple HCPs"""
    user_id = "test_user"

    dim_hcp = pd.DataFrame(
        {
            "hcp_mdm_id": [123, 456],
            "hcp_name": ["Dr. Alice Smith", "Dr. Bob Jones"],
            "primary_phyn_spcl_desc": ["Nephrology", "Rheumatology"],
        }
    )

    fact_hcp_interactions = pd.DataFrame(columns=["mdm_id"])
    fact_nba = pd.DataFrame(columns=["mdm_id", "published_date"])

    mock_data_path = Path("/mock/path")

    def mock_sync_user_data(uid):
        return mock_data_path

    def mock_read_csv(path):
        path_str = str(path)
        if "dim_hcp" in path_str:
            return dim_hcp
        elif "fact_hcp_interactions" in path_str:
            return fact_hcp_interactions
        elif "fact_nba" in path_str:
            return fact_nba
        return pd.DataFrame()

    monkeypatch.setattr(get_hcp_info, "sync_user_data", mock_sync_user_data)
    monkeypatch.setattr(pd, "read_csv", mock_read_csv)

    result = await get_hcp_info_tool.ainvoke(
        {
            "user_id": user_id,
            "hcp_mdm_ids": ["123", "456"],
            "include_publications": False,
        }
    )

    assert result is not None
    assert "Dr. Alice Smith" in result["context"]
    assert "Dr. Bob Jones" in result["context"]
    assert "<hcp_info_123>" in result["context"]
    assert "<hcp_info_456>" in result["context"]
    assert "and 1 more" in result["extra_kwargs"]["tool_details"].name


# ==================== Additional Coverage Tests ====================


def test_format_publications_unknown_last_pub_date():
    """Test publications section when pub_date column is missing"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123],
            "pmid": [111],
            "title": ["Paper 1"],
            "is_lupus_nephritis": [False],
            "is_nephrology": [True],
            "is_rheumatology": [False],
            "is_immunology": [False],
            "is_clinical_trial": [False],
            # Note: no pub_date column
        }
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=False,
    )

    assert "last_published: Unknown" in result
    assert "publication_years_range: Unknown" in result


def test_format_publications_year_range_exception():
    """Test publications section when year parsing fails"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123],
            "pmid": [111],
            "title": ["Paper 1"],
            "pub_date": ["invalid-date"],  # Invalid date format
            "is_lupus_nephritis": [False],
            "is_nephrology": [True],
            "is_rheumatology": [False],
            "is_immunology": [False],
            "is_clinical_trial": [False],
        }
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=False,
    )

    assert "<publications>" in result
    # Should handle the error gracefully


def test_format_publications_with_immunology_focus():
    """Test publications section with immunology focus area"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123, 123],
            "pmid": [111, 222],
            "title": ["Paper 1", "Paper 2"],
            "pub_date": ["2023-01-01", "2023-02-01"],
            "is_lupus_nephritis": [False, False],
            "is_nephrology": [False, False],
            "is_rheumatology": [False, False],
            "is_immunology": [True, True],  # 100% immunology
            "is_clinical_trial": [False, False],
        }
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=False,
    )

    assert "immunology_focus: 100.0%" in result
    assert "Immunology (100.0%)" in result


def test_format_publications_with_rheumatology_topic():
    """Test publications with rheumatology topic"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123],
            "pmid": [111],
            "title": ["Rheumatology Paper"],
            "pub_date": ["2023-01-01"],
            "is_lupus_nephritis": [False],
            "is_nephrology": [False],
            "is_rheumatology": [True],
            "is_immunology": [False],
            "is_clinical_trial": [False],
        }
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=False,
    )

    assert "'rheumatology'" in result or "rheumatology" in result


def test_format_publications_collaborator_parsing_error():
    """Test publications section when collaborator parsing fails"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123],
            "pmid": [111],
            "title": ["Paper 1"],
            "pub_date": ["2023-01-01"],
            "is_lupus_nephritis": [False],
            "is_nephrology": [True],
            "is_rheumatology": [False],
            "is_immunology": [False],
            "is_clinical_trial": [False],
            "matched_collaborator_names": [
                None
            ],  # None value will cause parsing to skip
            "matched_collaborator_ids": ["456"],
        }
    )
    dim_hcp = pd.DataFrame(
        {"hcp_mdm_id": [123, 456], "hcp_name": ["Dr. Test", "Dr. Collaborator"]}
    )

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=True,
    )

    assert "<collaborators_in_territory>" in result
    # Should handle parsing error gracefully


def test_format_publications_external_collaborator():
    """Test publications with external collaborator not in dim_hcp"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123],
            "pmid": [111],
            "title": ["Paper 1"],
            "pub_date": ["2023-01-01"],
            "is_lupus_nephritis": [False],
            "is_nephrology": [True],
            "is_rheumatology": [False],
            "is_immunology": [False],
            "is_clinical_trial": [False],
            "matched_collaborator_names": ["Dr. External Researcher"],
            "matched_collaborator_ids": ["999"],  # ID not in dim_hcp
        }
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=True,
    )

    assert "Dr. External Researcher" in result
    assert "co_authored_papers: 1" in result
    assert "in_territory: Unknown" in result


def test_format_publications_collaborator_exception_handling():
    """Test publications when collaborator lookup raises exception"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123],
            "pmid": [111],
            "title": ["Paper 1"],
            "pub_date": ["2023-01-01"],
            "is_lupus_nephritis": [False],
            "is_nephrology": [True],
            "is_rheumatology": [False],
            "is_immunology": [False],
            "is_clinical_trial": [False],
            "matched_collaborator_names": ["Dr. Test Collab"],
            "matched_collaborator_ids": ["invalid_id"],  # Invalid ID format
        }
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=True,
    )

    assert "<collaborators_in_territory>" in result
    # Should handle exception gracefully


def test_format_publications_clinical_trial_with_all_fields():
    """Test clinical trial publications with all optional fields"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123],
            "pmid": [111],
            "title": ["Clinical Trial Paper"],
            "pub_date": ["2023-01-01"],
            "pub_url": ["http://example.com/trial"],
            "is_lupus_nephritis": [False],
            "is_nephrology": [True],
            "is_rheumatology": [False],
            "is_immunology": [False],
            "is_clinical_trial": [True],
            "nct_id": ["NCT123456"],
            "trial_sponsor": ["Big Pharma Inc"],
            "trial_phase": ["Phase 3"],
        }
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=False,
    )

    assert "<clinical_trial_involvement>" in result
    assert "NCT123456" in result
    assert "Big Pharma Inc" in result
    assert "Phase 3" in result
    assert "pub_url: http://example.com/trial" in result


@pytest.mark.anyio
async def test_get_hcp_info_publications_file_not_found(monkeypatch):
    """Test get_hcp_info when publications file doesn't exist"""
    user_id = "test_user"

    dim_hcp = pd.DataFrame(
        {
            "hcp_mdm_id": [123],
            "hcp_name": ["Dr. Alice Smith"],
            "primary_phyn_spcl_desc": ["Nephrology"],
        }
    )

    fact_hcp_interactions = pd.DataFrame(columns=["mdm_id"])
    fact_nba = pd.DataFrame(columns=["mdm_id", "published_date"])

    mock_data_path = Path("/mock/path")

    def mock_sync_user_data(uid):
        return mock_data_path

    def mock_read_csv(path):
        path_str = str(path)
        if "dim_hcp" in path_str:
            return dim_hcp
        elif "fact_hcp_interactions" in path_str:
            return fact_hcp_interactions
        elif "fact_nba" in path_str:
            return fact_nba
        return pd.DataFrame()

    # Mock Path.exists to return False for publications file
    def mock_exists(self):
        if "fact_hcp_publications" in str(self):
            return False
        return True

    monkeypatch.setattr(get_hcp_info, "sync_user_data", mock_sync_user_data)
    monkeypatch.setattr(pd, "read_csv", mock_read_csv)
    monkeypatch.setattr(Path, "exists", mock_exists)

    result = await get_hcp_info_tool.ainvoke(
        {
            "user_id": user_id,
            "hcp_mdm_ids": ["123"],
            "include_publications": True,  # Request publications
        }
    )

    assert result is not None
    assert "Dr. Alice Smith" in result["context"]
    # Publications should not be in result since file doesn't exist
    assert (
        "<publications>" not in result["context"]
        or "No publications found" in result["context"]
    )


@pytest.mark.anyio
async def test_get_hcp_info_publications_load_exception(monkeypatch):
    """Test get_hcp_info when loading publications raises exception"""
    user_id = "test_user"

    dim_hcp = pd.DataFrame(
        {
            "hcp_mdm_id": [123],
            "hcp_name": ["Dr. Alice Smith"],
            "primary_phyn_spcl_desc": ["Nephrology"],
        }
    )

    fact_hcp_interactions = pd.DataFrame(columns=["mdm_id"])
    fact_nba = pd.DataFrame(columns=["mdm_id", "published_date"])

    mock_data_path = Path("/mock/path")

    def mock_sync_user_data(uid):
        return mock_data_path

    def mock_read_csv(path):
        path_str = str(path)
        if "dim_hcp" in path_str:
            return dim_hcp
        elif "fact_hcp_interactions" in path_str:
            return fact_hcp_interactions
        elif "fact_nba" in path_str:
            return fact_nba
        elif "fact_hcp_publications" in path_str:
            raise Exception("Simulated read error")
        return pd.DataFrame()

    # Mock Path.exists to return True for publications file
    def mock_exists(self):
        if "fact_hcp_publications" in str(self):
            return True
        return True

    monkeypatch.setattr(get_hcp_info, "sync_user_data", mock_sync_user_data)
    monkeypatch.setattr(pd, "read_csv", mock_read_csv)
    monkeypatch.setattr(Path, "exists", mock_exists)

    result = await get_hcp_info_tool.ainvoke(
        {"user_id": user_id, "hcp_mdm_ids": ["123"], "include_publications": True}
    )

    assert result is not None
    assert "Dr. Alice Smith" in result["context"]
    # Should handle exception gracefully and continue without publications


def test_format_publications_year_calculation_bare_exception(monkeypatch):
    """Test publications section when year calculation raises a bare exception (not just NaN)"""
    hcp_mdm_id = "123"
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123],
            "pmid": [111],
            "title": ["Paper 1"],
            "pub_date": ["2023-01-01"],
            "is_lupus_nephritis": [False],
            "is_nephrology": [True],
            "is_rheumatology": [False],
            "is_immunology": [False],
            "is_clinical_trial": [False],
        }
    )
    dim_hcp = pd.DataFrame({"hcp_mdm_id": [123], "hcp_name": ["Dr. Test"]})

    # Mock pd.to_datetime to raise only on 2nd call (year-range block); 1st call is last_pub
    original_to_datetime = pd.to_datetime
    pub_date_call_count = [0]

    def mock_to_datetime(*args, **kwargs):
        if len(args) > 0 and hasattr(args[0], "name") and args[0].name == "pub_date":
            pub_date_call_count[0] += 1
            if pub_date_call_count[0] == 2:
                raise ValueError("Simulated datetime parsing error")
        return original_to_datetime(*args, **kwargs)

    monkeypatch.setattr(pd, "to_datetime", mock_to_datetime)

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=False,
    )

    assert "publication_years_range: Unknown" in result
    assert "<publications>" in result


def test_format_publications_collaborator_split_exception():
    """Test publications when collaborator string splitting raises exception"""
    hcp_mdm_id = "123"

    # Create a DataFrame with malformed collaborator data that will cause split to fail
    fact_hcp_publications = pd.DataFrame(
        {
            "hcp_id": [123],
            "pmid": [111],
            "title": ["Paper 1"],
            "pub_date": ["2023-01-01"],
            "is_lupus_nephritis": [False],
            "is_nephrology": [True],
            "is_rheumatology": [False],
            "is_immunology": [False],
            "is_clinical_trial": [False],
            "matched_collaborator_names": ["Dr. Test"],
            "matched_collaborator_ids": ["456"],
        }
    )

    dim_hcp = pd.DataFrame(
        {"hcp_mdm_id": [123, 456], "hcp_name": ["Dr. Test", "Dr. Collaborator"]}
    )

    # Create a mock that will raise an exception when split is called
    class BadString:
        def __init__(self, value):
            self.value = value

        def split(self, sep):
            raise RuntimeError("Simulated split error")

        def __str__(self):
            return self.value

    # Replace the collaborator_names with our bad string
    fact_hcp_publications["matched_collaborator_names"] = fact_hcp_publications[
        "matched_collaborator_names"
    ].astype(object)
    fact_hcp_publications.at[0, "matched_collaborator_names"] = BadString("Dr. Test")

    result = format_publications_section(
        hcp_mdm_id,
        fact_hcp_publications,
        dim_hcp,
        publications_limit=5,
        include_collaborators=True,
    )

    # Should handle the exception gracefully and still produce output
    assert "<collaborators_in_territory>" in result
    assert "</collaborators_in_territory>" in result
