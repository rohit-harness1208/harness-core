"""render_table: what the model is told about it on chat and on voice."""

# Copied from ``libs/tenant_configs/clienta/tool_specs/render_table.py``. Changes: the builtin
# tool's spec (core ``ToolSpec``); text unchanged.

from control_plane.agent.tools.spec import ParamSpec, ToolSpec, VoiceBinding

CHAT_DESCRIPTION = """Put a table on screen from data you have already retrieved.

Use this whenever the rep asks to see something "in a table", "as a table",
"side by side" or "broken down by" — for example two brands' volumes for one
HCP, or a per-account comparison — and for any list of 5 or more items,
unless the rep asks for bullets or prose. Take the values from a tool result
you already have, exactly as returned; NEVER invent values or shorten text
cells (long cells collapse behind a "Show more" toggle on screen). Do not
also write the rows as a markdown table or read them out — call this and
then give one short line of headline.

Args:
    rows: The table body, one object per row, e.g.
        [{"brand": "RYBREVANT", "trx_13w": 12}, {"brand": "TAGRISSO", "trx_13w": 17}].
        Put the most important row first; long tables are trimmed from the
        end.
    columns: Optional column order and headers, e.g.
        [{"key": "brand", "label": "Brand"},
         {"key": "trx_13w", "label": "Eu TRx (13wk)", "align": "right"}].
        Always pass explicit labels — they are what the rep reads. Use
        align "right" for numbers. Omit this and the row keys are used
        as-is, which shows raw field names in the header.
    title: Short descriptive title, e.g. "Dr Wall - 13-week volume".
    sub_title_tags: Optional short context labels, e.g. ["Last 13 weeks"].
    sources: Optional source labels for the footer, e.g. ["Wizard sales"]."""

# Notes from the voice declaration this text moved out of:
# A voice transcript has no text-to-screen channel, so the table travels
# as a published card, the way render_chart works. Chat binds the same tool and
# gets the card as a ``table_data`` SSE event.
VOICE_DESCRIPTION = """
Put a table on screen from numbers you ALREADY have from a previous tool result. The rep sees it next to the transcript.

Use whenever the rep asks to see something "in a table", "as a table", "side by side" or "broken down by" — for example two brands' volumes for one HCP, or a per-account comparison. Also the default for any list of 5 or more items. This is the ONLY way to show a table on a call: never speak a table, and never read out pipes, dashes or column headers.

Input:
- rows: the table body, one object per row, taken from a tool result you already have. Never invent values. Most important row first.
- columns: the column order and headers, e.g. [{"key": "brand", "label": "Brand"}, {"key": "trx_13w", "label": "Eu TRx (13wk)", "align": "right"}]. Always pass labels — they are what the rep reads. Use align "right" for numbers.
- title, sub_title_tags, sources: optional.

You must still SAY the headline out loud — one or two lines naming the most important comparison. The table supports the answer, it is not the answer, and the rep may not be looking.
"""

SPEC = ToolSpec(
    name="render_table",
    chat_description=CHAT_DESCRIPTION,
    voice_description=VOICE_DESCRIPTION,
    params=(
        ParamSpec(
            "rows",
            {
                "type": "array",
                "items": {"type": "object"},
                "description": "Table body, one object per row, taken from a tool result you already have. Never invent values.",
            },
        ),
        ParamSpec(
            "columns",
            {
                "type": "array",
                "items": {"type": "object"},
                "description": 'Column order and headers: [{"key": "brand", "label": "Brand", "align": "left"}]. Always pass labels; align "right" for numbers.',
            },
        ),
        ParamSpec("title", {"type": "string", "description": "Table title."}),
        ParamSpec(
            "sub_title_tags",
            {
                "type": "array",
                "items": {"type": "string"},
                "description": 'Short context labels, e.g. ["Last 13 weeks"].',
            },
        ),
        ParamSpec(
            "sources",
            {
                "type": "array",
                "items": {"type": "string"},
                "description": "Source labels for the footer.",
            },
        ),
    ),
    voice_required=("rows",),
    voice=VoiceBinding(
        "render-table",
        "Putting that on screen.",
        "Almost done, thank you for your patience.",
    ),
)
