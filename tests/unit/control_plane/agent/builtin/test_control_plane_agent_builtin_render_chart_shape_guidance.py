"""The model picks render_chart's chart type, so what it is told decides the default.

The wizard SALES tools already choose their own chart in code (trend tools -> line,
rankings -> bar, period comparison -> grouped bar). render_chart is the path the model
chooses for itself - call activity, interactions over time, anything computed with
python_executor - and used to get one sentence of guidance.

The chart NAMES in that guidance are validated against ``_CHART_TYPES``, the same tuple
the voice schema enum is built from. The voice instruction used to say "bar", "line" or
"pie" while the enum only accepted the full class names, and the code comment beside the
enum records what a short name does: it is not in the tuple, so it silently defaults.

Copied from
tests/unit/tenant_configs/clienta/workflow_tools/test_render_chart_shape_guidance.py,
pointed at control_plane.agent.tools.builtin.render_chart and tools/specs (render_chart,
vocab).
"""

import importlib
import re

rc = importlib.import_module("control_plane.agent.tools.builtin.render_chart")
chart_spec = importlib.import_module(
    "control_plane.agent.tools.builtin.specs.render_chart"
)
vocab = importlib.import_module("control_plane.agent.tools.builtin.specs.vocab")

_NAME = re.compile(r"\b(?:\w*Chart\w*)\b")


def _chart_names(text: str) -> set[str]:
    return {m for m in _NAME.findall(text) if m != "render_chart"}


class TestTheChatDocstringMapsShapeToChart:
    DOC = rc.render_chart.description

    def test_a_trend_is_a_line_and_never_a_bar(self):
        assert "values over time -> SimpleLineChart" in self.DOC
        assert "Never a bar for a trend" in self.DOC

    def test_several_series_use_the_multi_series_line(self):
        assert "LineChartWithMultiSeries" in self.DOC.split("values over time", 1)[1]

    def test_categories_are_a_bar_and_periods_are_grouped(self):
        assert "compared or ranked" in self.DOC and "SimpleBarChart" in self.DOC
        assert "two periods side by side" in self.DOC and "GroupedBarChart" in self.DOC

    def test_a_table_ask_is_not_answered_with_a_chart(self):
        assert "asked for a TABLE, give a table, not a chart" in self.DOC

    def test_the_old_never_substitute_rule_survives(self):
        """The table sentence must not have displaced it: that rule is about a CHART
        request being answered with ASCII art, the opposite situation."""
        assert "NEVER draw ASCII" in self.DOC

    def test_every_chart_named_exists(self):
        assert _chart_names(self.DOC) <= set(rc._CHART_TYPES)


class TestTheVoiceInstructionAgreesWithItsEnum:
    TEXT = chart_spec.VOICE_DESCRIPTION

    def test_it_no_longer_offers_short_names_the_enum_rejects(self):
        assert '"bar", "line" or "pie"' not in self.TEXT

    def test_every_chart_named_is_in_the_enum(self):
        named = _chart_names(self.TEXT)
        assert named, "no chart names found - the scan would be vacuous"
        assert named <= set(rc._CHART_TYPES), named - set(rc._CHART_TYPES)

    def test_it_gives_the_same_shape_mapping(self):
        assert "never a bar for a trend" in self.TEXT
        assert "SimpleLineChart" in self.TEXT and "SimpleBarChart" in self.TEXT

    def test_it_still_forbids_charting_a_wizard_report_again(self):
        assert "never re-chart those" in self.TEXT

    def test_the_enum_is_still_built_from_the_tuple(self):
        import inspect

        assert "list(CHART_TYPES)" in inspect.getsource(chart_spec)
        assert (
            rc._CHART_TYPES is vocab.CHART_TYPES
        )  # the tool validates against the same tuple
