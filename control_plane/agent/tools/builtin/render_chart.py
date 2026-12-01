"""
``render_chart`` — turn data the agent already computed into a real rendered chart.

Why this exists: before it, the first client's ONLY chart path was ``wizard_sales_report``,
which attaches ``chart_data`` to its own sales results. Anything computed via
``python_executor`` — call activity, interaction trends, DEP progress, any ad-hoc
question — had no way to be drawn, so when a rep asked for "a month trend of calls
per day by visual" the agent correctly concluded it could not chart and fell back to
ASCII sparklines. The prompt even said so ("Only the wizard SALES/... tools produce
charts"), so this was honest behaviour against a real capability gap.

The delivery pipeline was already generic and complete: ``libs/workflow/agent.py``
scans EVERY tool message for ``additional_kwargs.chart_data`` and publishes a
``chart_data`` SSE event, which the frontend renders with ``PolarisChartCard``.
Nothing in it was wizard-specific. The only missing piece was a tool that lets the
agent hand over an arbitrary series — which is all this is.

**Named ``render_chart``, not ``plot_chart``, deliberately.** Another tenant already
binds a tool called ``plot_chart`` in its own provider, and the ONLY thing keeping it
out of that tenant's field-rep sessions is the name-based strip in ``agent.py``
(``_POLARIS_ONLY_TOOLS``). Reusing the name would force a change to that shared,
tenant-agnostic gate and would either strip this tool too or silently hand the other
tenant's field reps a tool they have never had. A distinct name keeps the blast
radius to this tenant and leaves shared code untouched.

No LLM is involved: the payload is validated structurally and passed straight
through. Row shapes are documented in the tool description rather than behind a
separate schema-lookup tool, so the agent formats correctly without an extra
round trip.
"""

# Copied from ``libs/tenant_configs/clienta/workflow_tools/tools/render_chart.py`` (by way of the
# client pack's copy). Changes: a core builtin tool (``RenderChart``, enabled per client
# with ``builtin_tools``); the spec and vocab are the builtin's (``builtin/specs``); stdlib
# logging. Tool name, description, args schema and behaviour unchanged.

import logging
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from control_plane.agent.tools.builtin.specs.render_chart import (
    SPEC as RENDER_CHART_SPEC,
)
from control_plane.agent.tools.builtin.specs.vocab import CHART_TYPES as _CHART_TYPES
from control_plane.agent.tools.langchain import LangChainTool

logger = logging.getLogger(__name__)

_MAX_ROWS = 400


# Axis titles are drawn rotated inside the plot height, so their budget is vertical
# pixels. Kept in step with _MAX_AXIS_LABEL_CHARS in wizard_tools.
_MAX_AXIS_LABEL_CHARS = 24


def _short_axis_label(text: str) -> str:
    """Trim an axis title to _MAX_AXIS_LABEL_CHARS on a word boundary.

    No ellipsis: "Eu TRx (equivalent" reads as a truncation and invites the reader
    to look for the rest, while "Eu TRx" reads as the label. Falls back to a hard
    cut only when the first word alone is over budget.
    """
    text = " ".join(text.split())
    if len(text) <= _MAX_AXIS_LABEL_CHARS:
        return text
    words = text.split(" ")
    out = ""
    for w in words:
        candidate = f"{out} {w}".strip()
        if len(candidate) > _MAX_AXIS_LABEL_CHARS:
            break
        out = candidate
    return out or text[:_MAX_AXIS_LABEL_CHARS]


@tool(description=RENDER_CHART_SPEC.chat_description)
def render_chart(
    chart_type: str,
    data: List[Dict[str, Any]],
    title: Optional[str] = None,
    sub_title_tags: Optional[List[str]] = None,
    sources: Optional[List[str]] = None,
    is_time_series: bool = False,
    y_axis_label: Optional[str] = None,
    x_axis_label: Optional[str] = None,
) -> dict:
    """Render a chart in the UI from data you have already computed.

    The description the model reads is ``RENDER_CHART_SPEC.chat_description`` (tool_specs/render_chart.py).
    """
    if not isinstance(data, list) or not data:
        return {
            "context": "render_chart: no data supplied, so no chart was drawn. "
            "Summarise the finding in text instead.",
            "extra_kwargs": {"tool_display_name": "Chart"},
        }

    rows = [r for r in data if isinstance(r, dict)]
    if not rows:
        return {
            "context": "render_chart: rows must be objects like "
            '{"name": ..., "<series>": <number>}. No chart drawn.',
            "extra_kwargs": {"tool_display_name": "Chart"},
        }

    # Truncate rather than refuse: an over-long series still charts usefully, and
    # dropping it entirely would push the agent back to ASCII.
    #
    # WHICH END matters. Time-series rows are documented oldest-first, so the tail
    # is the recent window — keeping the head would answer "calls over the last 30
    # days" with the OLDEST 400 points and quietly omit the period actually asked
    # about. Categorical rows are usually already ranked (top prescribers, biggest
    # movers), so there the head is the meaningful part.
    total_rows = len(rows)
    truncated = total_rows > _MAX_ROWS
    if truncated:
        rows = rows[-_MAX_ROWS:] if is_time_series else rows[:_MAX_ROWS]

    if chart_type not in _CHART_TYPES:
        # The card remaps across compatible families, so an unknown type is better
        # served by a sane default than by failing the whole request.
        logger.info("[render_chart] unknown chart_type=%r, defaulting", chart_type)
        chart_type = "SimpleLineChart" if is_time_series else "SimpleBarChart"

    chart: Dict[str, Any] = {"chart_type": chart_type, "data": rows}
    if title:
        chart["title"] = title
    if sub_title_tags:
        chart["sub_title_tags"] = sub_title_tags
    if sources:
        chart["sources"] = sources
    if is_time_series:
        chart["is_time_series"] = True
    # New keys; inert until the FE renders them (spec shared with that team). Emitted
    # now so the frontend change is a pure render with no backend dependency.
    # Trimmed, not trusted. The agent writes these, and the prompt only *asks* for
    # brevity — a 60-char label is rendered rotated inside the plot height, where it
    # wraps onto stacked lines and then truncates mid-word. Cutting on a word
    # boundary here produces a shorter honest label instead of a clipped one.
    if y_axis_label:
        chart["y_axis_label"] = _short_axis_label(y_axis_label)
    if x_axis_label:
        chart["x_axis_label"] = _short_axis_label(x_axis_label)

    logger.info(
        "[render_chart] type=%s rows=%d time_series=%s truncated=%s",
        chart_type,
        len(rows),
        is_time_series,
        truncated,
    )

    # Name the end that was kept: "first N" on a trend that actually shows the most
    # recent N would have the agent describe the wrong period with full confidence.
    # Counted over the usable (dict) rows, not the raw argument, so the number the
    # agent repeats matches what was really plotted.
    if truncated:
        kept = "most recent" if is_time_series else "first"
        note = f" (showing the {kept} {_MAX_ROWS} of {total_rows} points)"
    else:
        note = ""
    return {
        # The chart is rendered from extra_kwargs; this text is what the MODEL sees,
        # so keep it short — restating the series here would double the token cost
        # and tempt it into repeating the numbers as a table underneath the chart.
        "context": f"Chart rendered: {title or chart_type}{note}. "
        "Summarise the key insight in one or two lines; do not repeat the data.",
        "extra_kwargs": {"tool_display_name": "Chart", "chart_data": chart},
    }


class RenderChart(LangChainTool):
    """The builtin ``render_chart``: needs nothing from the session."""

    read_only = True  # draws or reads: nothing outside the turn changes

    def __init__(self) -> None:
        super().__init__(render_chart, spec=RENDER_CHART_SPEC)
