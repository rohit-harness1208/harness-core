"""Copied from ``tests/unit/workflow/test_redaction.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

"""
Unit tests for the shared transcript redaction helper
(``libs/workflow/helpers/redaction``).

Focus (ENG-630): HCP (doctor) names must NEVER be redacted — they are business
contacts required for HCP lookup / CRM logging, not patient PHI. That is
enforced by the summary prompt (which instructs the LLM to keep HCP names out
of ``phrases_to_redact`` and to phrase patient entries with context); the
redaction helper below only mechanically applies whatever phrases it is given.
"""

import sys
from pathlib import Path

src_path = Path(__file__).parent.parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

import pytest  # noqa: E402

from control_plane.agent.tools.redaction import (  # noqa: E402
    redact_pii_regex,
    redact_transcript_with_phrases,
)


def test_hcp_name_is_preserved_when_not_in_phrases():
    # The prompt keeps HCP names out of phrases_to_redact, so the helper leaves
    # them untouched in both the assistant confirmation and the rep reply while
    # still redacting the patient name it was given.
    transcript = [
        {
            "type": "ai",
            "data": {
                "content": "Are these the HCPs you met with? Dr. Jane Smith",
            },
        },
        {
            "type": "human",
            "data": {"content": "Yes, I met with Dr. Jane Smith about patient Bob"},
        },
    ]
    redacted = redact_transcript_with_phrases(transcript, ["patient Bob"])

    assert "Jane Smith" in redacted[0]["data"]["content"]
    assert "<redact>" not in redacted[0]["data"]["content"]
    assert "Jane Smith" in redacted[1]["data"]["content"]
    assert "<redact>patient Bob</redact>" in redacted[1]["data"]["content"]


def test_redaction_applies_to_list_content_text_items():
    transcript = [
        {
            "type": "ai",
            "data": {
                "content": [
                    {"type": "text", "text": "The patient Bob was mentioned"},
                    {"type": "other", "text": "Bob should not be touched here"},
                ]
            },
        }
    ]
    redacted = redact_transcript_with_phrases(transcript, ["Bob"])
    items = redacted[0]["data"]["content"]
    assert items[0]["text"] == "The patient <redact>Bob</redact> was mentioned"
    # Non-text content items are left untouched.
    assert items[1]["text"] == "Bob should not be touched here"


def test_redaction_noop_without_phrases():
    transcript = [{"type": "human", "data": {"content": "hello"}}]
    assert redact_transcript_with_phrases(transcript, []) is transcript


class TestRedactPiiRegex:
    """Phrase-independent structured-PII scrub (``redact_pii_regex``).

    Covers the shapes the fallback summary must strip when no LLM phrase list
    is available, and pins that clinical / adverse-event vocabulary survives.
    """

    @pytest.mark.parametrize(
        "text,secret,label",
        [
            (
                "email me at jane.doe@example.com please",
                "jane.doe@example.com",
                "EMAIL",
            ),
            ("call 415-555-0132 tomorrow", "415-555-0132", "PHONE"),
            ("cell (415) 555 0132", "(415) 555 0132", "PHONE"),
            ("ssn 123-45-6789 on file", "123-45-6789", "SSN"),
            ("DOB 04/12/1980 noted", "04/12/1980", "DOB"),
            ("born 4-12-80", "4-12-80", "DOB"),
            ("MRN 00123456 attached", "00123456", "MRN"),
            ("record number 4457821", "4457821", "MRN"),
            ("lives at 123 Main Street", "123 Main Street", "ADDRESS"),
            ("account 900123456 flagged", "900123456", "ID"),
        ],
    )
    def test_structured_pii_is_redacted(self, text, secret, label):
        out = redact_pii_regex(text)
        assert secret not in out
        assert f"[REDACTED:{label}]" in out

    def test_clinical_terms_are_preserved(self):
        clinical = (
            "Patient developed grade 2 CRS and ICANS with neurotoxicity after "
            "Tecvayli step-up dosing; discussed Talvey and Carvykti, plus "
            "teclistamab and cilta-cel. Managed with tocilizumab. Dose 1.5 mg."
        )
        out = redact_pii_regex(clinical)
        for term in [
            "CRS",
            "ICANS",
            "neurotoxicity",
            "Tecvayli",
            "Talvey",
            "Carvykti",
            "teclistamab",
            "cilta-cel",
            "tocilizumab",
            "1.5 mg",
        ]:
            assert term in out
        assert "[REDACTED" not in out

    def test_mixed_pii_and_clinical(self):
        text = (
            "Dr. Smith (dr.smith@clinic.org, 415-555-0132) reported grade 3 "
            "CRS and ICANS after teclistamab; MRN 00998877."
        )
        out = redact_pii_regex(text)
        assert "dr.smith@clinic.org" not in out
        assert "415-555-0132" not in out
        assert "00998877" not in out
        assert "CRS" in out
        assert "ICANS" in out
        assert "teclistamab" in out

    @pytest.mark.parametrize(
        "text",
        [
            # Clinical dosing shorthand: "Dr" here is the honorific, not "Drive".
            "500 mg Dr Smith",
            "patient on 500 mg",
            # Imaging shorthand: "CT" is a scan, not "Court".
            "64 CT scan",
            "ordered a 64 CT of the chest",
            # Dose values must never be read as a house number.
            "1.5 mg",
            "started 10 mg twice daily",
        ],
    )
    def test_clinical_dosing_imaging_not_redacted_as_address(self, text):
        # The tightened ADDRESS pattern must bias toward under-redacting rare
        # addresses rather than ever stripping dosing / imaging context.
        out = redact_pii_regex(text)
        assert "[REDACTED:ADDRESS]" not in out
        assert out == text

    @pytest.mark.parametrize(
        "text,secret",
        [
            ("123 Main St, Springfield IL", "123 Main St"),
            ("45 Oak Avenue", "45 Oak Avenue"),
            ("clinic at 500 Market Boulevard downtown", "500 Market Boulevard"),
        ],
    )
    def test_real_addresses_still_redacted(self, text, secret):
        out = redact_pii_regex(text)
        assert secret not in out
        assert "[REDACTED:ADDRESS]" in out

    def test_non_string_returned_unchanged(self):
        assert redact_pii_regex(None) is None
        assert redact_pii_regex("") == ""
