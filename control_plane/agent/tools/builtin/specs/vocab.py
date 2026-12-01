"""Lists of allowed values that both a tool and its spec need, defined once.

A spec's parameter schema may enumerate these (voice declares an enum so a near-miss spoken name
cannot dispatch nothing); the tool validates against the same tuple, so the two cannot disagree.
"""

# Copied from ``libs/tenant_configs/clienta/tool_specs/vocab.py``. Changes: the builtin
# tools' copy; text unchanged.

# Chart types PolarisChartCard can render. Kept to the families that actually
# apply to field data; the card additionally REMAPS between compatible families
# (see its `detectFamily`), so a close-enough choice still renders.
CHART_TYPES = (
    "SimpleLineChart",
    "SimpleBarChart",
    "SimpleAreaChart",
    "SimplePieChart",
    "DonutChart",
    "StackedBarChart",
    "GroupedBarChart",
    "LineChartWithMultiSeries",
)
