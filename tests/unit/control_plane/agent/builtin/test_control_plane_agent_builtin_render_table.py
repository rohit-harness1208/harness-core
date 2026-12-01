"""
Gates for ``render_table`` — the table card shared by voice and chat.

It began as the tool that closed voice's tabular gap, and is now also bound to the
chat agent so both surfaces show (and export) the same card. Originally reported: asked "show me the tagrisso and rybrevant vols for Dr Allison Wall in a
table format", CHAT renders a table and VOICE cannot. Voice is already at parity on
charts and maps, which made it read as a regression. It is not — it is four
deliberate blockers stacked, and no table channel behind any of them:

  1. ``assist.py`` <output_formatting_instructions>: "No markdown, tables, bullet
     lists, or asterisks." Correct as written, because the only thing voice can do
     with model TEXT is speak it. On the realtime path the on-screen transcript is
     the STT's transcription of the audio, so model-authored text never reaches the
     screen at all; on the classic path a markdown table is read aloud, pipes and
     all.
  2. ``assist.py`` names a CLOSED set of publishable cards — render_chart plus the
     four map tools, "exactly these, and nothing else".
  3. ``get_analysis`` (voice's route to python_executor-style analytics) tells the
     inner chat agent "Plain prose, no tables or markdown", then ``_strip_markdown``
     regex-deletes any table that survives, then returns a plain STRING with no
     ``extra_kwargs`` — so the publish path cannot fire for it, and it bypasses
     ``tool_invocation_service`` entirely.
  4. ``_UI_PAYLOAD_KEYS`` had no ``table_data`` entry.

Chat used to get ordinary GFM markdown tables in the assistant text (rendered by
``UnifiedMarkdown``); it now gets this card as a ``table_data`` SSE event so the
two surfaces match. Voice has no text-to-screen channel, so the ONLY way it can
show a table is a published card — which is exactly the shape ``render_chart``
already proved.

So these tests care about one thing above all: that the payload lands under
``extra_kwargs.table_data`` in the shape the frontend consumes, and that the model
is told to SAY the headline rather than read the grid out loud. Everything else is
graceful degradation, because a tool that refuses is a tool the agent routes around
— straight back to reading pipes aloud.

Copied from tests/unit/tenant_configs/clienta/workflow_tools/test_render_table.py, pointed
at control_plane.agent.tools.builtin.render_table. Not copied: TestWiredForVoiceAndChat
(the old provider maps and voice declarations: the J&J ToolProvider parity tests cover
the maps), TestThePublishPathCarriesIt (the old workflow publish service) and
TestPromptTellsTheAgentToUseIt (old voice prompt text).
"""

import pytest

from control_plane.agent.tools.builtin.render_table import (
    _MAX_COLUMNS,
    _MAX_ROWS,
    render_table,
)

_ROWS = [
    {"brand": "RYBREVANT", "trx_13w": 12, "prev_13w": 9},
    {"brand": "TAGRISSO", "trx_13w": 17, "prev_13w": 19},
]
_COLUMNS = [
    {"key": "brand", "label": "Brand"},
    {"key": "trx_13w", "label": "Eu TRx (13wk)", "align": "right"},
    {"key": "prev_13w", "label": "Previous 13wk", "align": "right"},
]


def _run(**kwargs) -> dict:
    return render_table.invoke(kwargs)


class TestPayloadReachesTheRenderer:
    def test_table_data_is_attached_where_the_publish_path_scans_for_it(self):
        """tool_invocation_service._build_publish_events reads extra_kwargs keys.
        Put it anywhere else and the table silently never renders."""
        out = _run(rows=_ROWS, columns=_COLUMNS, title="Volumes")
        assert out["extra_kwargs"]["table_data"]["rows"] == _ROWS

    def test_shape_matches_the_frontend_contract(self):
        table = _run(
            rows=_ROWS,
            columns=_COLUMNS,
            title="Volumes",
            sub_title_tags=["Last 13 weeks"],
            sources=["Wizard sales"],
        )["extra_kwargs"]["table_data"]

        assert table["columns"] == _COLUMNS
        assert table["rows"] == _ROWS
        assert table["title"] == "Volumes"
        assert table["sub_title_tags"] == ["Last 13 weeks"]
        assert table["sources"] == ["Wizard sales"]

    def test_a_display_name_is_set_for_the_transcript_chip(self):
        out = _run(rows=_ROWS, columns=_COLUMNS)
        assert out["extra_kwargs"]["tool_display_name"] == "Table"

    def test_the_model_is_told_not_to_read_the_grid_aloud(self):
        """The whole point on voice. Without this the agent narrates every cell,
        which is worse than the markdown table it was stopped from writing."""
        context = _run(rows=_ROWS, columns=_COLUMNS, title="Volumes")["context"]
        assert "do not read" in context.lower()

    def test_the_context_does_not_restate_the_data(self):
        """Restating rows doubles the token cost and invites the model to speak
        them. Mirrors the same rule in render_chart."""
        context = _run(rows=_ROWS, columns=_COLUMNS, title="Volumes")["context"]
        assert "RYBREVANT" not in context
        assert "12" not in context


class TestColumnsAreForgiving:
    def test_columns_are_derived_from_the_rows_when_omitted(self):
        table = _run(rows=_ROWS)["extra_kwargs"]["table_data"]
        assert [c["key"] for c in table["columns"]] == ["brand", "trx_13w", "prev_13w"]

    def test_derived_labels_do_not_invent_casing(self):
        """Underscores become spaces and nothing else. The web card Title-Cases
        some display values already, and guessing here turns 'trx_13w' into
        'Trx 13W' — inventing a house style the rest of the app does not use."""
        table = _run(rows=_ROWS)["extra_kwargs"]["table_data"]
        labels = {c["key"]: c["label"] for c in table["columns"]}
        assert labels["trx_13w"] == "trx 13w"

    def test_plain_string_columns_are_normalized(self):
        """The model will pass ["brand", "trx_13w"] sooner or later."""
        table = _run(rows=_ROWS, columns=["brand", "trx_13w"])["extra_kwargs"][
            "table_data"
        ]
        assert table["columns"] == [
            {"key": "brand", "label": "brand"},
            {"key": "trx_13w", "label": "trx 13w"},
        ]

    def test_a_column_without_a_label_falls_back_to_its_key(self):
        table = _run(rows=_ROWS, columns=[{"key": "brand"}])["extra_kwargs"][
            "table_data"
        ]
        assert table["columns"] == [{"key": "brand", "label": "brand"}]

    def test_an_unknown_align_is_dropped_not_passed_through(self):
        """The FE switches on this; an arbitrary string would fall through its
        own default and is better omitted than guessed at."""
        table = _run(
            rows=_ROWS, columns=[{"key": "brand", "label": "Brand", "align": "middle"}]
        )["extra_kwargs"]["table_data"]
        assert "align" not in table["columns"][0]

    @pytest.mark.parametrize("align", ["left", "right", "center"])
    def test_supported_aligns_survive(self, align):
        table = _run(
            rows=_ROWS, columns=[{"key": "brand", "label": "Brand", "align": align}]
        )["extra_kwargs"]["table_data"]
        assert table["columns"][0]["align"] == align

    def test_a_column_naming_a_key_no_row_has_is_kept(self):
        """Forgiving on purpose: the FE renders a blank cell, which is a better
        outcome than dropping the column the rep asked for."""
        table = _run(rows=_ROWS, columns=["brand", "nrx_13w"])["extra_kwargs"][
            "table_data"
        ]
        assert [c["key"] for c in table["columns"]] == ["brand", "nrx_13w"]


class TestDegradesRatherThanRefuses:
    def test_no_rows_means_no_payload_but_still_guidance(self):
        out = _run(rows=[])
        assert "table_data" not in out["extra_kwargs"]
        assert "no data" in out["context"].lower()

    def test_a_non_list_rows_argument_is_a_schema_error_by_design(self):
        """Where the tolerance boundary sits, and why.

        Per-ELEMENT junk degrades gracefully (below) because that is the realistic
        failure mode — one bad row in an otherwise good result. A ``rows`` that is
        not a list at all is a wrong-TYPE call, and tolerating it would mean
        annotating ``rows: Any``, which erases "array" from the schema the model
        is given. Better to keep the schema honest and let pydantic say so.
        """
        import pydantic

        with pytest.raises(pydantic.ValidationError):
            _run(rows="not a list")

    def test_rows_that_are_not_objects_are_filtered_out(self):
        out = _run(rows=[{"brand": "RYBREVANT"}, "junk", 7])
        assert out["extra_kwargs"]["table_data"]["rows"] == [{"brand": "RYBREVANT"}]

    def test_rows_that_are_all_junk_degrade_to_guidance(self):
        out = _run(rows=["junk", 7])
        assert "table_data" not in out["extra_kwargs"]

    def test_too_many_rows_are_truncated_from_the_head(self):
        """Tabular answers are ranked or short; the head is the meaningful part.
        (render_chart keeps the TAIL for time series — a trend's recent window.)"""
        rows = [{"n": i} for i in range(_MAX_ROWS + 25)]
        table = _run(rows=rows)["extra_kwargs"]["table_data"]
        assert len(table["rows"]) == _MAX_ROWS
        assert table["rows"][0] == {"n": 0}

    def test_truncation_is_named_in_the_context(self):
        """So the agent says "the top 50 of 75" instead of implying it is all."""
        rows = [{"n": i} for i in range(_MAX_ROWS + 25)]
        context = _run(rows=rows)["context"]
        assert str(_MAX_ROWS) in context
        assert str(_MAX_ROWS + 25) in context

    def test_too_many_columns_are_truncated(self):
        wide = [{f"c{i}": i for i in range(_MAX_COLUMNS + 4)}]
        table = _run(rows=wide)["extra_kwargs"]["table_data"]
        assert len(table["columns"]) == _MAX_COLUMNS

    def test_optional_keys_are_omitted_when_absent_not_sent_as_none(self):
        """A null title would render as an empty header band."""
        table = _run(rows=_ROWS)["extra_kwargs"]["table_data"]
        for key in ("title", "sub_title_tags", "sources"):
            assert key not in table


class TestNeverPublishesABlankCard:
    """Cursor bugbot on PR #1746. ``_normalize_columns`` fell back to row keys only
    when ``columns`` was omitted or empty — NOT when every entry was dropped by the
    loop. So a labels-only payload, which the voice schema permits and the tool
    description actively invites ("Always pass labels"), normalized to ``[]``, and
    the tool still attached ``table_data`` and told the model "Table rendered".

    Two things made that worse than a blank card:

    * ``columns`` is authoritative for what the FE draws, so an empty list renders
      nothing at all — while the agent, told the table rendered, says "I've put
      that up". That is exactly the false-hope defect test_voice_honest_offers.py
      exists to prevent, arriving through the payload instead of the prompt.
    * the FE contract handed to that team GUARANTEES columns and rows are non-empty
      whenever table_data is emitted, so they were told not to defend against it.
    """

    def test_labels_only_columns_fall_back_to_the_row_keys(self):
        """The realistic bad call: the model gives headers but forgets `key`."""
        table = _run(rows=_ROWS, columns=[{"label": "Brand"}, {"label": "Eu TRx"}])[
            "extra_kwargs"
        ]["table_data"]
        assert [c["key"] for c in table["columns"]] == ["brand", "trx_13w", "prev_13w"]

    @pytest.mark.parametrize(
        "columns",
        [
            [{"label": "Brand"}],  # no key
            [{}],  # empty object
            [1, 2, 3],  # not objects or strings
            ["", "   "],  # blank strings
            [{"key": ""}],  # empty key
            [None],
        ],
        ids=["no-key", "empty-obj", "numbers", "blank-strings", "empty-key", "none"],
    )
    def test_any_unusable_column_list_falls_back_rather_than_blanking(self, columns):
        table = _run(rows=_ROWS, columns=columns)["extra_kwargs"]["table_data"]
        assert table["columns"], f"blank card published for columns={columns!r}"

    def test_columns_are_never_empty_when_a_table_is_published(self):
        """The invariant the FE contract promises. Holds however columns arrive."""
        for columns in (None, [], [{"label": "x"}], ["ok"], [{"key": "brand"}]):
            out = _run(rows=_ROWS, columns=columns)
            table = out["extra_kwargs"].get("table_data")
            if table is not None:
                assert table["columns"]
                assert table["rows"]

    def test_no_columns_and_no_derivable_keys_publishes_nothing(self):
        """Belt and braces. Rows are already filtered to non-empty dicts, so this
        needs a pathological key to reach — but the invariant must not depend on
        that filter staying exactly as it is."""
        out = _run(rows=[{"": 1}], columns=[{"label": "x"}])
        assert "table_data" not in out["extra_kwargs"]

    def test_it_does_not_claim_a_table_rendered_when_none_did(self):
        out = _run(rows=[{"": 1}], columns=[{"label": "x"}])
        assert "rendered" not in out["context"].lower()


class TestTheDescriptionIsSurfaceNeutral:
    """The docstring is the tool description chat sees on every turn; it must not
    carry voice-only instructions or contradict the prompt's bullets-if-asked rule."""

    def test_it_does_not_tell_chat_to_read_the_grid_out_loud(self):
        assert "out loud" not in render_table.description

    def test_it_defers_to_a_rep_who_asks_for_bullets_or_prose(self):
        assert "bullets or prose" in render_table.description

    def test_the_result_context_does_not_say_read_out(self):
        out = _run(rows=_ROWS)
        assert "read the table out" not in out["context"]
        assert "do not read out or repeat the rows" in out["context"]
