"""
Gates for ``render_chart`` — the tool that closes clienta's non-wizard charting gap.

Reported bug: asked for "a month trend of call per day by visual", the agent
produced ASCII sparklines. Its own reasoning trace said why — *"Since I won't be
able to use plotting libraries, I can create an ASCII chart instead"* — and it was
**right**: the only clienta chart producer was ``wizard_sales_report``, ``plot_chart``
exists solely under gene (and is stripped for non-polaris sources anyway), and
``python_executor`` had no chart channel. The prompt said as much.

What already worked: ``libs/workflow/agent.py`` scans EVERY tool message for
``additional_kwargs.chart_data`` and emits an SSE event the frontend renders with
``PolarisChartCard``. Nothing in that path was wizard-specific — the only missing
piece was a tool that lets the agent hand over an arbitrary series.

So these tests care about one thing above all: that the payload lands under
``extra_kwargs.chart_data`` in the shape the frontend consumes. Everything else is
graceful-degradation, because a tool that refuses is a tool the agent routes around
— straight back to ASCII.

Copied from tests/unit/tenant_configs/clienta/workflow_tools/test_render_chart.py, pointed
at control_plane.agent.tools.builtin.render_chart. Not copied:
TestRegisteredForTheChatAgent (the J&J ToolProvider tests cover the tool list; the
plot_chart name check reads the old agent) and TestPromptTellsTheAgentToUseIt (old
prompt text).
"""

import pytest

from control_plane.agent.tools.builtin.render_chart import (
    render_chart,
)

_SERIES = [
    {"name": "2026-08-01", "calls": 3},
    {"name": "2026-08-02", "calls": 5},
]


def _run(**kwargs) -> dict:
    return render_chart.invoke(kwargs)


class TestPayloadReachesTheRenderer:
    def test_chart_data_is_attached_where_the_agent_scans_for_it(self):
        """agent.py reads additional_kwargs.chart_data off the tool message. Put it
        anywhere else and the chart silently never renders."""
        out = _run(chart_type="SimpleLineChart", data=_SERIES, title="Calls per day")
        assert out["extra_kwargs"]["chart_data"]["data"] == _SERIES

    def test_shape_matches_the_frontend_contract(self):
        """The FE type is {data, title?, chart_type?} (plus optional hints)."""
        chart = _run(chart_type="SimpleBarChart", data=_SERIES, title="Calls")[
            "extra_kwargs"
        ]["chart_data"]
        assert chart["chart_type"] == "SimpleBarChart"
        assert chart["title"] == "Calls"
        assert isinstance(chart["data"], list)

    def test_optional_decorations_are_omitted_when_unset(self):
        """Absent keys rather than nulls — the card treats a missing key as 'no
        subtitle', and an explicit None renders an empty label."""
        chart = _run(chart_type="SimpleLineChart", data=_SERIES)["extra_kwargs"][
            "chart_data"
        ]
        for key in ("title", "sub_title_tags", "sources", "is_time_series"):
            assert key not in chart, key

    def test_time_series_hint_is_forwarded(self):
        """PolarisChartCard reads is_time_series to scale the x axis as dates."""
        chart = _run(chart_type="SimpleLineChart", data=_SERIES, is_time_series=True)[
            "extra_kwargs"
        ]["chart_data"]
        assert chart["is_time_series"] is True

    def test_the_model_facing_text_does_not_repeat_the_series(self):
        """The context is what the LLM sees. Echoing the rows there doubles the
        token cost and invites it to print a table under the chart."""
        out = _run(chart_type="SimpleLineChart", data=_SERIES, title="Calls per day")
        assert "2026-08-01" not in out["context"]
        assert "Calls per day" in out["context"]


class TestDegradesRatherThanRefuses:
    """A hard failure sends the agent back to ASCII, which is the bug."""

    def test_empty_data_returns_no_chart_but_does_not_raise(self):
        """Reachable through the tool: [] satisfies the schema, so the guard in the
        function is what stops an empty card being rendered."""
        out = _run(chart_type="SimpleLineChart", data=[])
        assert "chart_data" not in out["extra_kwargs"]
        assert "no chart" in out["context"].lower()

    @pytest.mark.parametrize("bad", [None, "not-a-list", [1, 2, 3]])
    def test_malformed_data_is_rejected_at_the_schema_boundary(self, bad):
        """LangChain validates args against the tool schema BEFORE the function
        runs, so these never reach our guards — the model gets a validation error
        and can retry with corrected rows. Asserted so nobody "fixes" this by
        loosening the annotation to Any, which would remove the very type
        information that tells the model what shape to send.
        """
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            _run(chart_type="SimpleLineChart", data=bad)

    def test_unknown_chart_type_falls_back_instead_of_failing(self):
        """The card remaps across compatible families, so a bad type is far better
        served by a sane default than by dropping the chart."""
        chart = _run(chart_type="PieOfPieChart3D", data=_SERIES)["extra_kwargs"][
            "chart_data"
        ]
        assert chart["chart_type"] == "SimpleBarChart"

    def test_unknown_chart_type_on_a_time_series_defaults_to_a_line(self):
        chart = _run(chart_type="nonsense", data=_SERIES, is_time_series=True)[
            "extra_kwargs"
        ]["chart_data"]
        assert chart["chart_type"] == "SimpleLineChart"

    def test_an_over_long_time_series_keeps_the_MOST_RECENT_window(self):
        """Rows are documented oldest-first, so slicing the head would answer
        "calls over the last 30 days" with the oldest 400 points and silently drop
        the period the rep asked about."""
        rows = [{"name": f"d{i}", "calls": i} for i in range(500)]
        out = _run(chart_type="SimpleLineChart", data=rows, is_time_series=True)
        plotted = out["extra_kwargs"]["chart_data"]["data"]

        assert len(plotted) == 400
        assert plotted[-1]["name"] == "d499", "newest point was dropped"
        assert plotted[0]["name"] == "d100"
        # And the agent must be told which end it is looking at.
        assert "most recent 400 of 500" in out["context"]

    def test_an_over_long_categorical_series_keeps_the_head(self):
        """Categorical rows arrive ranked (top prescribers, biggest movers), so the
        head is the meaningful part — the opposite end from a trend."""
        rows = [{"name": f"hcp{i}", "value": 500 - i} for i in range(500)]
        out = _run(chart_type="SimpleBarChart", data=rows)
        plotted = out["extra_kwargs"]["chart_data"]["data"]

        assert plotted[0]["name"] == "hcp0"
        assert plotted[-1]["name"] == "hcp399"
        assert "first 400 of 500" in out["context"]

    def test_a_series_within_the_cap_is_untouched_and_unannotated(self):
        rows = [{"name": f"d{i}", "calls": i} for i in range(30)]
        out = _run(chart_type="SimpleLineChart", data=rows, is_time_series=True)
        assert len(out["extra_kwargs"]["chart_data"]["data"]) == 30
        assert "showing the" not in out["context"]
