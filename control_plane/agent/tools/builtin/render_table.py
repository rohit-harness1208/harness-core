"""
``render_table`` — put a real table card on screen, on voice AND chat.

Voice has no text channel to the screen. On the realtime pipeline the on-screen
transcript is the STT's transcription of the AUDIO, so model-authored text never
reaches the screen at all; on the classic pipeline the model's text goes to TTS
and a markdown table is read out, pipes and all. That is why the voice prompt
banned tables outright, and the ban was right — the missing piece was never
permission, it was a channel.

The channel already exists and is tenant-agnostic:
``tool_invocation_service._build_publish_events`` forwards any recognised UI
payload on a tool result to the LiveKit ``ui_action`` topic, which the voice
overlay renders as a live card. ``render_chart`` proved the shape; this is the
same move for rows and columns, and the only new plumbing is one
``_UI_PAYLOAD_KEYS`` entry.

Chat used to be left on plain GFM markdown tables, which rendered fine but had no
title, no sources footer, no expand, and no CSV export — so the same question
looked different (and exported differently) depending on whether the rep asked it
by voice or by text. It is now bound to the chat agent too: the agent emits a
``table_data`` SSE event (``agent._table_card_events``) and the frontend draws the
same ``PolarisTableCard`` the voice overlay uses, with Show more on long cells and
Download CSV. Small ad-hoc tables can still be written as markdown.

Note this does NOT fix a table asked of ``get_analysis``: that path tells the
inner chat agent "plain prose, no tables", strips any surviving markdown table by
regex, and returns a bare string with no ``extra_kwargs``. Call this tool with
numbers already in hand, exactly as for a chart.

No LLM is involved: the payload is validated structurally and passed through.
"""

# Copied from ``libs/tenant_configs/clienta/workflow_tools/tools/render_table.py`` (by way of the
# client pack's copy). Changes: a core builtin tool (``RenderTable``, enabled per client
# with ``builtin_tools``); the spec is the builtin's (``builtin/specs``); stdlib logging.
# Tool name, description, args schema and behaviour unchanged.

import logging
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from control_plane.agent.tools.builtin.specs.render_table import (
    SPEC as RENDER_TABLE_SPEC,
)
from control_plane.agent.tools.langchain import LangChainTool

logger = logging.getLogger(__name__)

# The card is compact (voice overlay beside a live transcript, or inline in chat),
# so this is a display budget, not a data budget. Truncate rather than refuse: a clipped
# table still answers the question, where a refusal sends the agent back to
# reading numbers out one by one.
_MAX_ROWS = 50
_MAX_COLUMNS = 8

# Alignments the frontend switches on. Anything else is dropped rather than
# forwarded — an arbitrary string would fall through the card's own default, so
# omitting the key says the same thing more honestly.
_ALIGNMENTS = ("left", "right", "center")


def _derive_label(key: str) -> str:
    """Column key -> header label, underscores to spaces and NOTHING else.

    Deliberately does not title-case. ``trx_13w`` would become "Trx 13W", which
    is neither the column's name nor a style used anywhere else in the app — and
    the web card already Title-Cases some display values, so guessing a second
    house style here compounds it. An explicit ``label`` is always preferred and
    the tool description asks for one.
    """
    return str(key).replace("_", " ").strip()


def _normalize_columns(
    columns: Optional[List[Any]], rows: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    """``columns`` -> the frontend's ``[{key, label, align?}]``, forgivingly.

    Accepts objects, plain strings (the model will pass ``["brand", "trx_13w"]``
    sooner or later), or nothing at all — in which case the keys of the first row
    are used, in insertion order, so the table matches the order the agent built
    its data in.

    A column naming a key no row carries is KEPT: the card renders a blank cell,
    which beats silently dropping the column the rep asked about.

    The fallback also covers a list whose entries are ALL unusable, not just an
    absent one. A labels-only payload (``[{"label": "Brand"}]``) is a realistic
    call — the voice schema leaves the objects unconstrained and the tool
    description asks for labels — and normalizing it to ``[]`` would publish a
    card with no columns while telling the agent the table rendered.
    """
    declared = _normalize_entries(columns if isinstance(columns, list) else [])
    if declared:
        return declared
    return _normalize_entries(_keys_in_row_order(rows))


def _keys_in_row_order(rows: List[Dict[str, Any]]) -> List[str]:
    """Every key across the rows, first-seen order.

    Insertion order, not sorted: it matches the order the agent built its data
    in, which is the order it is about to talk about.
    """
    seen: List[str] = []
    for row in rows:
        for key in row:
            if key not in seen:
                seen.append(key)
    return seen


def _normalize_entries(entries: List[Any]) -> List[Dict[str, str]]:
    """One pass over column entries, dropping the unusable ones."""
    out: List[Dict[str, str]] = []

    for entry in entries:
        if isinstance(entry, dict):
            key = entry.get("key")
            if key is None or str(key).strip() == "":
                continue
            column: Dict[str, str] = {
                "key": str(key),
                "label": str(entry.get("label") or _derive_label(key)),
            }
            align = entry.get("align")
            if align in _ALIGNMENTS:
                column["align"] = align
            out.append(column)
        elif isinstance(entry, str) and entry.strip():
            out.append({"key": entry, "label": _derive_label(entry)})

        if len(out) >= _MAX_COLUMNS:
            break

    return out


@tool(description=RENDER_TABLE_SPEC.chat_description)
def render_table(
    # ``List[Any]``, not ``List[Dict[str, Any]]``, on purpose. LangChain builds a
    # pydantic schema from these annotations and validates BEFORE the body runs,
    # so a stricter type turns one malformed row into a hard ValidationError —
    # i.e. a refusal, mid-call, which is precisely what sends the agent back to
    # reading the numbers out loud. The declared VOICE schema still says
    # "array of object" (see tool_specs/render_table.py), so the model is told the right
    # shape; this only decides what happens when it gets it slightly wrong.
    rows: List[Any],
    columns: Optional[List[Any]] = None,
    title: Optional[str] = None,
    sub_title_tags: Optional[List[str]] = None,
    sources: Optional[List[str]] = None,
) -> dict:
    """Put a table on screen from data you have already retrieved.

    The description the model reads is ``RENDER_TABLE_SPEC.chat_description`` (tool_specs/render_table.py).
    """
    if not isinstance(rows, list) or not rows:
        return {
            "context": "render_table: no data supplied, so no table was drawn. "
            "Say the finding in a sentence instead.",
            "extra_kwargs": {"tool_display_name": "Table"},
        }

    clean_rows = [r for r in rows if isinstance(r, dict) and r]
    if not clean_rows:
        return {
            "context": "render_table: rows must be objects like "
            '{"brand": "RYBREVANT", "trx_13w": 12}. No table drawn.',
            "extra_kwargs": {"tool_display_name": "Table"},
        }

    # Head, not tail. A tabular answer is either short or already ranked (top
    # prescribers, biggest movers), so the first rows are the ones asked about.
    # This is the opposite end from render_chart's time-series truncation, where
    # the recent window is at the tail — same principle, different data shape.
    total_rows = len(clean_rows)
    truncated = total_rows > _MAX_ROWS
    if truncated:
        clean_rows = clean_rows[:_MAX_ROWS]

    normalized_columns = _normalize_columns(columns, clean_rows)
    if not normalized_columns:
        # Unreachable via the rows filter above (every kept row is a non-empty
        # dict, so there is always a key to fall back to) — but the FE contract
        # promises columns and rows are non-empty WHENEVER table_data is emitted,
        # and that invariant must not depend on a filter three lines up staying
        # exactly as it is. Publishing nothing is the honest failure: an empty
        # `columns` renders no cells at all, and a "Table rendered" context on
        # top of that has the agent announce a card the rep cannot see.
        return {
            "context": "render_table: no usable columns, so no table was drawn. "
            "Say the finding in a sentence instead.",
            "extra_kwargs": {"tool_display_name": "Table"},
        }

    table: Dict[str, Any] = {"columns": normalized_columns, "rows": clean_rows}
    # Omitted rather than sent as null: an empty title renders as a blank header
    # band on the card.
    if title:
        table["title"] = title
    if sub_title_tags:
        table["sub_title_tags"] = sub_title_tags
    if sources:
        table["sources"] = sources

    logger.info(
        "[render_table] rows=%d columns=%d truncated=%s",
        len(clean_rows),
        len(normalized_columns),
        truncated,
    )

    note = f" (showing the first {_MAX_ROWS} of {total_rows} rows)" if truncated else ""
    return {
        # The table renders from extra_kwargs; this text is what the MODEL sees.
        # Keep it short and do NOT restate the rows — repeating them here doubles
        # the token cost and is exactly what tempts the agent into reading the
        # grid out on a voice call.
        "context": f"Table rendered: {title or 'on screen'}{note}. "
        "Give the single most important comparison in one or two lines; "
        "do not read out or repeat the rows.",
        "extra_kwargs": {"tool_display_name": "Table", "table_data": table},
    }


class RenderTable(LangChainTool):
    """The builtin ``render_table``: needs nothing from the session."""

    read_only = True  # draws or reads: nothing outside the turn changes

    def __init__(self) -> None:
        super().__init__(render_table, spec=RENDER_TABLE_SPEC)
