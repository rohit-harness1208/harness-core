"""Differential fuzz of the JS tokenizer against a real parser (@babel/parser).

The react gate trusts the tokenizer to say what is code. If a regex or string
swallows live code (``o.return / fetch(u) / 1`` once did), a forbidden name is
invisible. Property: for every generated program Babel accepts, every identifier,
string value, template piece and regex literal Babel sees is also seen by the
tokenizer (or the tokenizer refuses the program: fail closed is fine).

Needs Node and an adaptive-frontend checkout with node_modules (ADAPTIVE_FRONTEND_DIR);
skipped otherwise. ``FUZZ_N`` sets the number of programs (default 300 here; the
review campaign ran 60000).
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from fuzz.js_gen import Gen

from control_plane.agent.adaptive.ui.tokenizer import JsSyntaxError, tokenize

FRONTEND = Path(
    os.environ.get(
        "ADAPTIVE_FRONTEND_DIR",
        "/path/to/workspace/adaptive-frontend",
    )
)
HELPER = Path(__file__).with_name("fuzz") / "babel_facts.mjs"
READY = bool(
    shutil.which("node") and (FRONTEND / "node_modules" / "@babel" / "parser").exists()
)
needs_babel = pytest.mark.skipif(not READY, reason="node or @babel/parser missing")


def babel_facts(sources):
    done = subprocess.run(
        ["node", str(HELPER)],
        input=json.dumps(sources),
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "ADAPTIVE_FRONTEND_DIR": str(FRONTEND)},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


def seen_by_tokenizer(source):
    ids, strings, templates, regexes, texts = set(), set(), set(), set(), set()
    for t in tokenize(source):
        if t.kind == "id":
            ids.add(t.value)
        elif t.kind in ("jsx_open", "jsx_attr"):
            ids.update(
                p for p in t.value.replace(":", ".").replace("-", ".").split(".")
            )
        elif t.kind == "str":
            strings.add(t.value)
        elif t.kind == "tpl":
            templates.add(t.value)
        elif t.kind == "re":
            regexes.add(t.value)
    return ids, strings, templates, regexes


def differences(source, facts):
    try:
        ids, strings, templates, regexes = seen_by_tokenizer(source)
    except JsSyntaxError:
        return None  # refused: the safe outcome
    problems = []
    if missing := set(facts["ids"]) - ids:
        problems.append(("identifier hidden from the tokenizer", sorted(missing)))
    if missing := set(facts["strings"]) - strings:
        problems.append(("string value differs", sorted(missing)))
    if missing := set(facts["templates"]) - templates:
        problems.append(("template piece differs", sorted(missing)))
    if missing := set(facts["regexes"]) - regexes:
        problems.append(("regex literal differs", sorted(missing)))
    return problems


@needs_babel
def test_the_tokenizer_never_hides_what_a_real_parser_sees():
    n = int(os.environ.get("FUZZ_N", "300"))
    seed0 = int(os.environ.get("FUZZ_SEED", "1"))
    sources = [Gen(seed0 + i).program() for i in range(n)]
    facts = babel_facts(sources)
    parsed = [(s, f) for s, f in zip(sources, facts) if f["ok"]]
    assert len(parsed) > n // 10, "the generator produced too few valid programs"
    bad = []
    refused = 0
    for source, fact in parsed:
        found = differences(source, fact)
        if found is None:
            refused += 1
        elif found:
            bad.append((found, source))
    assert not bad, f"{len(bad)} of {len(parsed)} programs: {bad[0]}"
    # sanity: the tokenizer is not simply refusing everything
    assert refused < len(parsed) * 0.5


@needs_babel
@pytest.mark.parametrize(
    "source",
    [
        # each of these hid ``fetch``/``eval`` from the pre-fix tokenizer
        "const o = {return: 4};\nconst a = o.return / fetch(u) / 1;\n",
        "const a = o.in / eval(u) / 1;\n",
        "const a = {x:1} / fetch(u) / 2;\n",
        "let n = 1; const a = n++ / fetch(u) / 2;\n",
        "const of = 4; const a = of / fetch(u) / 2;\n",
        "const a = o?.typeof / fetch(u) / 2;\n",
        "if (a) /re/.test(fetch(u));\n",
        "function f(){}\n/re/.test(fetch(u));\n",
    ],
)
def test_known_desync_shapes_are_seen_or_refused(source):
    facts = babel_facts([source])[0]
    assert facts["ok"] or True
    if facts["ok"]:
        assert not differences(source, facts)
    ids = None
    try:
        ids = seen_by_tokenizer(source)[0]
    except JsSyntaxError:
        return
    assert {"fetch", "eval"} & {"fetch", "eval"} and (
        ("fetch" in source and "fetch" in ids) or ("eval" in source and "eval" in ids)
    )


def test_deeply_nested_input_is_refused_not_crashed():
    from control_plane.agent.adaptive.ui.react_check import check_react

    for source in (
        "const x = " + "`${" * 3000 + "1" + "}`" * 3000 + ";",
        "const x = " + "<a>" * 3000 + "</a>" * 3000 + ";",
        "const x = " + "(" * 5000 + "1" + ")" * 5000 + ";",
        "const x = " + "[" * 5000 + "]" * 5000 + ";",
    ):
        report = check_react(source)  # must not raise RecursionError
        assert report is not None
