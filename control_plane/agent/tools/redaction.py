"""
Shared transcript redaction helper used by WorkflowProvider implementations.

Copied from ``libs/workflow/helpers/redaction.py``, unchanged.
"""

import copy
import re
from typing import Dict, List

from libs.logging.logging import get_logger

logger = get_logger(__name__)


def redact_transcript_with_phrases(
    transcript: List[Dict], phrases_to_redact: List[str]
) -> List[Dict]:
    """Apply redaction to transcript using regex-based phrase matching."""
    if not phrases_to_redact:
        return transcript

    redacted_transcript = copy.deepcopy(transcript)

    escaped_phrases = [
        re.escape(phrase.strip())
        for phrase in phrases_to_redact
        if isinstance(phrase, str) and phrase.strip()
    ]
    if not escaped_phrases:
        return redacted_transcript

    pattern = "|".join(f"({phrase})" for phrase in escaped_phrases)
    regex = re.compile(pattern, re.IGNORECASE)

    logger.debug(f"Applying redaction with {len(escaped_phrases)} phrases")
    for phrase in phrases_to_redact:
        if isinstance(phrase, str) and phrase.strip():
            logger.debug(f"Redacting phrase: '{phrase}'")

    def redact_text(text: str) -> str:
        if not isinstance(text, str):
            return text
        return regex.sub(lambda m: f"<redact>{m.group()}</redact>", text)

    for event in redacted_transcript:
        if not isinstance(event, dict):
            continue
        data = event.get("data", {})
        content = data.get("content")
        if isinstance(content, str):
            data["content"] = redact_text(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    item["text"] = redact_text(item.get("text", ""))

    return redacted_transcript


# ---------------------------------------------------------------------------
# Phrase-INDEPENDENT (regex) PII/PHI redaction.
#
# Unlike ``redact_transcript_with_phrases`` (which needs an upstream LLM to
# have already identified the exact phrases to remove), this pass matches
# *structured* PII by shape — emails, phone numbers, SSNs, dates/DOBs,
# street addresses, and long numeric IDs (MRN-style). It is deliberately
# limited to structured identifiers so it does NOT touch clinical / adverse-
# event vocabulary (e.g. CRS, ICANS, neurotoxicity, drug and regimen names),
# which are alphabetic tokens and never match these numeric/format patterns.
#
# This is BEST-EFFORT: it cannot catch free-text PII such as patient names,
# which only the phrase-based path (LLM-identified) removes. Use it where a
# non-empty record must be produced without an LLM phrase list available.
# ---------------------------------------------------------------------------

_PII_PATTERNS = [
    # Emails.
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    # US SSN (NNN-NN-NNNN). Run before the generic phone/ID passes.
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    # Phone numbers: optional +1/country prefix, 3-3-4 grouping with common
    # separators (space, dot, dash) or none.
    (
        "PHONE",
        re.compile(
            r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"
        ),
    ),
    # Numeric dates / DOB: M/D/YYYY, M-D-YY, etc.
    ("DOB", re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")),
    # Labeled medical-record / record numbers.
    (
        "MRN",
        re.compile(
            r"\b(?:MRN|medical\s+record(?:\s+number)?|record\s+(?:number|no))"
            r"[:#\s]*[A-Z]?\d{2,}\b",
            re.IGNORECASE,
        ),
    ),
    # Street addresses: a house number, then one-or-more CAPITALIZED
    # street-name words, then a street-type suffix — matched WITHOUT
    # re.IGNORECASE so capitalization is load-bearing. Two deliberate
    # tightenings keep clinical dosing/imaging shorthand out of the match
    # (bias: under-redact the rare real address rather than ever redact
    # clinical content):
    #   * a negative lookahead drops the match when a measurement / imaging
    #     unit (mg, mL, mcg, g, CT, MRI, …) occupies the street-name slot, so
    #     "500 mg Dr Smith" and "64 CT scan" are never touched;
    #   * the ambiguous abbreviations "Dr"/"Ct" are excluded entirely — a real
    #     address must spell out "Drive"/"Court" — since they collide with
    #     "Dr <name>" and "CT" imaging shorthand.
    (
        "ADDRESS",
        re.compile(
            r"\b\d{1,6}\s+"
            r"(?!(?i:mg|ml|mcg|mcl|g|kg|cm|mm|ct|mri|pet|ekg|ecg|iu|units?)\b)"
            r"(?:[A-Z][A-Za-z0-9.'-]*\s+){1,4}"
            r"(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Lane|Ln|Drive|"
            r"Court|Way|Place|Pl|Terrace|Ter|Circle|Cir|Highway|Hwy)\b\.?"
        ),
    ),
    # Long numeric IDs (MRN/account-style), 7+ digits. Runs last so it does not
    # consume the digits already handled by the more specific passes above.
    ("ID", re.compile(r"\b[A-Za-z]{0,3}\d{7,}\b")),
]


def redact_pii_regex(text: str) -> str:
    """Redact structured PII/PHI from free text by shape (no phrase list needed).

    Replaces emails, phone numbers, SSNs, dates/DOBs, MRN-style IDs, and street
    addresses with ``[REDACTED:<type>]`` markers. Clinical / adverse-event
    terms (CRS, ICANS, neurotoxicity, drug names, etc.) are alphabetic and are
    intentionally preserved — the patterns only match numeric/format-shaped
    identifiers.

    BEST-EFFORT: does not catch free-text PII such as names. Returns ``text``
    unchanged when it is not a non-empty string.
    """
    if not isinstance(text, str) or not text:
        return text
    for label, pattern in _PII_PATTERNS:
        text = pattern.sub(f"[REDACTED:{label}]", text)
    return text
