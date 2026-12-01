"""render_chart: what the model is told about it on chat and on voice."""

# Copied from ``libs/tenant_configs/clienta/tool_specs/render_chart.py``. Changes: the builtin
# tool's spec (core ``ToolSpec``); text unchanged.

from control_plane.agent.tools.builtin.specs.vocab import CHART_TYPES
from control_plane.agent.tools.spec import ParamSpec, ToolSpec, VoiceBinding

CHAT_DESCRIPTION = """Render a chart in the UI from data you have already computed.

Use this whenever the rep asks to see something "as a chart/graph/plot/visual"
and the numbers did NOT come from a wizard sales tool (those chart themselves).
Typical: call activity per day, interactions over time, DEP progress. Compute
the series with python_executor first, then pass the rows here. NEVER draw ASCII
art, sparklines or markdown tables as a substitute — call this instead.

Row shapes (the chart family is detected from the keys):
  - time series / categories: {"name": "2026-08-01", "calls": 3} — one key per
    series; several numeric keys renders as multi-series.
  - proportions: {"name": "Face-to-face", "value": 222}

Args:
    chart_type: One of SimpleLineChart, SimpleBarChart, SimpleAreaChart,
        SimplePieChart, DonutChart, StackedBarChart, GroupedBarChart,
        LineChartWithMultiSeries. Pick by the SHAPE of the data:
          - values over time -> SimpleLineChart, or LineChartWithMultiSeries
            for several series (two brands by week). Never a bar for a trend.
          - categories compared or ranked (top accounts) -> SimpleBarChart.
          - two periods side by side per category -> GroupedBarChart.
          - parts of a whole -> SimplePieChart or DonutChart.
        If the rep asked for a TABLE, give a table, not a chart.
    data: The rows, oldest first for a time series. Keep it to the points worth
        showing — daily over 6 months is unreadable, so aggregate to weeks.
    title: Short descriptive title, e.g. "Calls per day - last 30 days".
    sub_title_tags: Optional short context labels, e.g. ["Last 30 days"].
    sources: Optional source labels for the footer, e.g. ["CRM call activity"].
    is_time_series: True when the x axis is a date, so it is scaled as time.
    y_axis_label: The measure in 2-3 words with its unit — "Calls",
        "Eu TRx". Always set it; a bare 0/8/16/24 axis says nothing. Name
        it, never explain it: longer titles wrap and truncate.
    x_axis_label: What the x axis steps through — "Week ending", "Day".
        Same 2-3 word limit."""

# Notes from the voice declaration this text moved out of:
# The chart_type enum in the voice schema below is derived from vocab.CHART_TYPES (the tuple the
# tool validates with), never hand-listed. A short name like "bar" is not in that tuple, so it
# falls through render_chart's unknown-type branch and silently defaults — a requested pie would
# come back a bar.
VOICE_DESCRIPTION = """
Put a chart on screen from numbers you ALREADY have from a previous tool result. The rep sees it next to the transcript.

Use when the rep asks to see something as a chart, graph or visual and the numbers did not come from a wizard report — wizard reports chart themselves, so never re-chart those.

Input:
- chart_type: SimpleLineChart or LineChartWithMultiSeries for values over time (never a bar for a trend); SimpleBarChart to compare or rank; GroupedBarChart for two periods; SimplePieChart or DonutChart for parts of a whole.
- data: the rows to plot, as objects. Take these from a tool result you already have; never invent numbers to fill a chart.
- title, x_axis_label, y_axis_label, is_time_series: optional.

You must still SAY the finding out loud — the chart supports the answer, it is not the answer. The rep may not be looking.
"""

SPEC = ToolSpec(
    name="render_chart",
    chat_description=CHAT_DESCRIPTION,
    voice_description=VOICE_DESCRIPTION,
    params=(
        ParamSpec(
            "chart_type",
            {
                "type": "string",
                "enum": list(CHART_TYPES),
                "description": "Chart shape, chosen by the data as described above.",
            },
        ),
        ParamSpec(
            "data",
            {
                "type": "array",
                "items": {"type": "object"},
                "description": "Rows to plot, taken from a tool result you already have. Never invent values.",
            },
        ),
        ParamSpec("title", {"type": "string", "description": "Chart title."}),
        ParamSpec("x_axis_label", {"type": "string", "description": "X axis label."}),
        ParamSpec("y_axis_label", {"type": "string", "description": "Y axis label."}),
        ParamSpec(
            "is_time_series",
            {"type": "boolean", "description": "True when the x axis is time."},
        ),
        ParamSpec("sub_title_tags"),
        ParamSpec("sources"),
    ),
    voice_required=("chart_type", "data"),
    voice=VoiceBinding(
        "render-chart",
        "Putting that on screen.",
        "Almost done, thank you for your patience.",
    ),
)
