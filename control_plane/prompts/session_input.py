"""The user message of a session extraction: the session date, then the run's messages."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Optional

from control_plane.prompts.layout import Layout

INPUT = Path(__file__).resolve().parent / "session_extract" / "input.md"


def session_extract_input(messages: Any, session_date: Optional[str] = None) -> str:
    """The session's messages (transcript + tool calls and results) for the model.

    The session date (ISO, the rep's local date) comes first so relative dates resolve
    against the session, not the model's clock. A bad date is left out."""
    body = (
        messages
        if isinstance(messages, str)
        else json.dumps(messages, default=str, ensure_ascii=False)
    )
    header = ""
    if session_date:
        try:
            weekday = date.fromisoformat(session_date).strftime("%A")
            header = Layout.read(Path(f"{INPUT}#session_date")).fill(
                {"date": session_date, "weekday": weekday}
            )
        except ValueError:
            header = ""
    return header + Layout.read(Path(f"{INPUT}#messages")).fill({"body": body})
