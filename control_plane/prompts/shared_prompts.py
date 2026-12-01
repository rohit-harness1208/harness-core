"""Prompts every client shares, owned by the core: the chat session title, the rating of
a saved call note, and the figure extraction for publication pages.

The wording is in ``shared/*.md``. A client supplies only what is its own: for the title,
its terminology block (so field shorthand maps to proper names).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from pydantic import BaseModel, Field

from control_plane.prompts.layout import Layout

SHARED = Path(__file__).resolve().parent / "shared"


def session_title_prompt(
    conversation_turns: Sequence[str], terminology: str = ""
) -> str:
    """The prompt that names a chat session from its turns."""
    return Layout.read(SHARED / "session_title.md").fill(
        {
            "context": "\n".join(conversation_turns),
            "terminology_block": f"\n{terminology}\n" if terminology else "",
        }
    )


class ConversationLogRating(BaseModel):
    facts_quantifiable: bool = Field(
        description="True if the log contains specific products, dosages, patient numbers, or data"
    )
    customer_cues: bool = Field(
        description="True if the log contains direct sentiment, quotes, non-verbal cues, or specific objections"
    )
    strategy: bool = Field(
        description="True if the log links to business goals, overcoming barriers, or identification of gaps"
    )
    actionability: bool = Field(
        description="True if the log contains clear, specific next steps (not just 'follow up')"
    )
    score: int = Field(
        description="Rating score from 1-5 based on dimension presence (1=Minimal, 2=Low, 3=Limited, 4=Partially Impactful, 5=Impactful)"
    )
    insight_level: str = Field(description="The Classification Label")
    feedback: str = Field(
        description="A brief recommendation message for the user to improve their notes"
    )


def log_rating_prompt(log_entry: str) -> str:
    """The prompt that rates a saved call note's insight quality."""
    return Layout.read(SHARED / "log_rating.md").fill({"log": log_entry or ""})


def figure_extraction_prompt() -> str:
    """The prompt that digitizes one scientific PDF page image into JSON."""
    return Layout.read(SHARED / "figure_extraction.md").text
