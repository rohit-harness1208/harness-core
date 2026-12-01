"""Data by reference: results get handles, a react card binds them as DATA, the values are appended as
one inert JSON literal, and a bad reference is refused with its fix. Off unless the client opts in."""

import json

import pytest

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.ui.pipeline import UiPipeline
from control_plane.agent.adaptive.ui.results import (
    MARK,
    DataRefError,
    ResultBook,
    literal,
    strip_literal,
)

TABLE = json.dumps(
    {"ok": True, "columns": ["hcp", "trx"], "rows": [["Ana", 12], ["Bo", 7]]}
)
DESIGN = DesignSystem.from_metadata(
    {"design_system": {"tokens": {"space-4": "16px"}, "components": ["Card", "Table"]}}
)
SRC = (
    "import {Card, Table} from '@design-system';\n"
    "export default function App(){ return <Card title=\"Top\"><Table columns={['HCP','Rx']} "
    "rows={DATA.rows.map(r => [r.hcp, r.trx])}/></Card>; }"
)


def test_a_table_result_gets_a_handle_and_becomes_row_objects():
    book = ResultBook()
    h = book.add("query_data", [{"type": "text", "text": TABLE}])
    assert h == "r1"
    assert book.resolve({"rows": "r1"}) == {
        "rows": [{"hcp": "Ana", "trx": 12}, {"hcp": "Bo", "trx": 7}]
    }
    assert book.note(h) == "[result r1 from query_data: 2 rows, fields hcp, trx]"


def test_errors_and_plain_text_are_not_data():
    book = ResultBook()
    assert book.add("t", json.dumps({"ok": False, "error": {"code": "x"}})) is None
    assert book.add("t", "just words") is None
    assert book.add("t", "42") is None


def test_bad_references_are_refused_with_their_fix():
    book = ResultBook()
    book.add("t", TABLE)
    with pytest.raises(DataRefError) as e:
        book.resolve({"rows": "r9"})
    assert "r1" in e.value.hint
    with pytest.raises(DataRefError):
        book.resolve({"not a name": "r1"})
    with pytest.raises(DataRefError):
        book.resolve({})
    big = ResultBook()
    big.add("t", json.dumps([{"a": i} for i in range(1500)]))
    with pytest.raises(DataRefError) as e:
        big.resolve({"rows": "r1"})
    assert "at most" in e.value.message


def test_the_literal_is_inert_and_replaceable():
    lit = literal({"rows": [{"s": '</script> "; alert(1)'}]})
    assert (
        "</script>" in lit
    )  # JSON-escaped text, not markup: ASCII only, one expression
    assert all(ord(c) < 128 for c in lit)
    body, had = strip_literal("export default function A(){}" + lit)
    assert body == "export default function A(){}" and had
    assert strip_literal("no data here") == ("no data here", False)
    assert MARK in lit


async def test_the_pipeline_appends_the_bound_data_and_judges_only_the_models_code():
    book = ResultBook()
    book.add("query_data", TABLE)
    ui = UiPipeline(design=DESIGN, modes=("react",), results=book)
    out = await ui.process(
        {"artifact_id": "top", "kind": "react", "source": SRC, "data": {"rows": "r1"}}
    )
    assert out.ok, out.message()
    body, had = strip_literal(out.artifact.source)
    assert had and body == SRC
    assert (
        '"hcp": "Ana"' in out.artifact.source
        and out.artifact.source.rstrip().endswith(";")
    )


async def test_a_later_patch_keeps_the_data_and_a_new_binding_replaces_it():
    book = ResultBook()
    book.add("q", TABLE)
    ui = UiPipeline(design=DESIGN, modes=("react",), results=book)
    await ui.process(
        {"artifact_id": "top", "kind": "react", "source": SRC, "data": {"rows": "r1"}}
    )
    patched = await ui.process(
        {
            "artifact_id": "top",
            "patches": [{"find": 'title="Top"', "replace": 'title="Best"'}],
        }
    )
    assert patched.ok, patched.message()
    assert (
        "Best" in patched.artifact.source and '"hcp": "Ana"' in patched.artifact.source
    )
    book.add("q", json.dumps({"columns": ["hcp", "trx"], "rows": [["Cy", 1]]}))
    again = await ui.process(
        {"artifact_id": "top", "kind": "react", "source": SRC, "data": {"rows": "r2"}}
    )
    assert (
        again.ok
        and '"Cy"' in again.artifact.source
        and '"Ana"' not in again.artifact.source
    )
    assert again.artifact.source.count(MARK) == 1


async def test_the_refusals():
    book = ResultBook()
    book.add("q", TABLE)
    ui = UiPipeline(design=DESIGN, modes=("react",), results=book)
    unknown = await ui.process(
        {"artifact_id": "a", "kind": "react", "source": SRC, "data": {"rows": "r7"}}
    )
    assert not unknown.ok and unknown.violations[0].rule == "data_ref"
    unused = await ui.process(
        {
            "artifact_id": "a",
            "kind": "react",
            "data": {"rows": "r1"},
            "source": "import {Card} from '@design-system'; export default function App(){ return <Card title=\"x\"/>; }",
        }
    )
    assert not unused.ok and "never reads DATA" in unused.message()
    unbound = await ui.process({"artifact_id": "a", "kind": "react", "source": SRC})
    assert not unbound.ok and "no data was bound" in unbound.message()
    off = UiPipeline(design=DESIGN, modes=("react",))
    refused = await off.process(
        {"artifact_id": "a", "kind": "react", "source": SRC, "data": {"rows": "r1"}}
    )
    assert not refused.ok and "not available" in refused.message()
    html = await UiPipeline(design=DESIGN, results=book).process(
        {
            "artifact_id": "h",
            "kind": "html",
            "source": "<p>x</p>",
            "data": {"rows": "r1"},
        }
    )
    assert not html.ok and "react" in html.message()


async def test_the_middleware_tells_the_model_the_handle_of_a_clients_data_tool_only():
    from langchain_core.messages import ToolMessage

    from control_plane.agent.adaptive.middleware import AdaptiveTools

    book = ResultBook()
    mw = object.__new__(AdaptiveTools)
    mw.results = book
    msg = ToolMessage(content=[{"type": "text", "text": TABLE}], tool_call_id="c1")
    mw._with_handle("query_data", msg)
    assert (
        msg.content[-1]["text"].strip()
        == "[result r1 from query_data: 2 rows, fields hcp, trx]"
    )
    plain = ToolMessage(content="hello", tool_call_id="c2")
    mw._with_handle("echo", plain)
    assert plain.content == "hello"


async def test_any_tools_result_gets_a_handle_but_the_agents_own_meta_tools_do_not():
    from types import SimpleNamespace

    from langchain_core.messages import ToolMessage

    from control_plane.agent.adaptive.middleware import META_TOOLS, AdaptiveTools

    assert {"tool", "skill", "present"} <= META_TOOLS

    class Runner:
        async def run_calls(self, calls, messages, context, tools, **kw):
            return [ToolMessage(content=TABLE, tool_call_id=calls[0]["id"])]

    created = SimpleNamespace(name="score_hcps", version=SimpleNamespace(number=1))
    client = SimpleNamespace(name="query_data", version=None)
    meta = SimpleNamespace(name="tool", version=None)
    tools = {t.name: t for t in (created, client, meta)}

    mw = object.__new__(AdaptiveTools)
    mw.results = ResultBook()
    mw.runner = Runner()
    mw.context = SimpleNamespace(run_id="r", timer=None)

    async def current():
        return tools

    mw._current = current

    async def call(name):
        request = SimpleNamespace(
            tool_call={"name": name, "id": "c", "args": {}},
            tool=None,
            state={"messages": []},
        )
        return await mw.awrap_tool_call(request, None)

    for name in ("query_data", "score_hcps"):  # a client's tool and one the agent wrote
        message = await call(name)
        assert (
            "[result r" in message.content[-1]["text"]
            if isinstance(message.content, list)
            else "[result r" in message.content
        )
    plain = await call("tool")  # the agent's own bookkeeping is not data
    assert "[result r" not in str(plain.content)
    assert [h for h, _, _ in mw.results.items()] == ["r1", "r2"]


def test_the_prompt_teaches_it_only_when_it_is_on(services):
    from control_plane.agent.adaptive.turn import prompt_section

    assert "Showing data without copying it" not in prompt_section(
        DESIGN, services, "", ""
    )
    services.data_refs = True
    assert "DATA.rows" in prompt_section(DESIGN, services, "", "")
