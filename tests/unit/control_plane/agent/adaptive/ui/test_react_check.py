"""The ui.react static gate: good cards pass, an adversarial corpus is refused."""

from __future__ import annotations

import pytest

from control_plane.agent.adaptive.ui.react_check import (
    ReactPolicy,
    check_react,
    policy_for,
)
from control_plane.agent.adaptive.ui.tokenizer import JsSyntaxError, tokenize

POLICY = policy_for(
    ["Card", "Stat", "Stack", "Badge", "Button"],
    ["text", "surface", "accent", "space-2", "space-4", "radius-md", "muted"],
)

GOOD = """
import { useState, useMemo } from 'react';
import { Card, Stat, Stack, Badge, Button } from '@design-system';

type Row = { label: string; value: number };

const Bar = ({ pct }: { pct: number }) => (
  <div style={{ width: `${pct}%`, height: 'var(--space-2)', background: 'var(--accent)' }} />
);

export default function Dose({ rows = [] as Row[] }) {
  const [open, setOpen] = useState(false);
  const total = useMemo(() => rows.reduce((a, r) => a + r.value, 0), [rows]);
  return (
    <Card title="Weekly dose">
      <Stack gap="md">
        <Stat label="Total" value={total} />
        {rows.map((r, i) => (
          <div key={i} style={{ padding: 'var(--space-2)', color: 'var(--text)', flex: 1, top: 0 }}>
            {r.label} <Badge>{r.value}</Badge>
            <Bar pct={Math.min(100, r.value)} />
          </div>
        ))}
        <Button onClick={() => setOpen(!open)}>{open ? 'Hide' : 'Show'} notes</Button>
        {open && <p style={{ margin: 0 }}>Top performers 100% done; a / b is division</p>}
      </Stack>
    </Card>
  );
}
"""


def rules(source: str, policy: ReactPolicy = POLICY) -> set[str]:
    return {v.rule for v in check_react(source, policy).violations}


def wrap(body: str, imports: str = "") -> str:
    return (
        "import { useState } from 'react';\n"
        "import { Card } from '@design-system';\n"
        f"{imports}\nexport default function C() {{\n{body}\n}}\n"
    )


def test_good_card_is_accepted_and_reports_tokens():
    report = check_react(GOOD, POLICY)
    assert report.ok, report.violations
    assert set(report.tokens_used) == {"space-2", "accent", "text"}
    assert set(report.components_used) == {"Card", "Stat", "Stack", "Badge", "Button"}


def test_tokenizer_decodes_escapes_and_skips_comments():
    toks = tokenize(
        'const a = "\\u0063onstructor"; // fetch(\n/* eval */ x = a / 2 / 3'
    )
    strings = [t.value for t in toks if t.kind == "str"]
    assert strings == ["constructor"]
    assert not any(t.value in ("fetch", "eval") for t in toks if t.kind == "id")
    assert [t.kind for t in toks if t.kind == "re"] == []  # division, not regex


def test_tokenizer_rejects_unbalanced_jsx():
    with pytest.raises(JsSyntaxError):
        tokenize("const a = <div><span></div>;")


ESCAPES = {
    "fetch": 'const r = fetch("/x");',
    "fetch-alias": "const f = fetch; f('x');",
    "xhr": "const x = new XMLHttpRequest();",
    "websocket": "const s = new WebSocket('wss://a');",
    "worker": "const w = new Worker('a.js');",
    "eval": "eval('1');",
    "function-ctor": "const f = new Function('return 1');",
    "function-call": "Function('return 1')();",
    "window": "window.alert(1);",
    "window-parent": "window.parent.postMessage('x', '*');",
    "parent-bare": "const p = parent;",
    "top-bare": "top.location = 'x';",
    "self-bare": "const s = self;",
    "document-cookie": "const c = document.cookie;",
    "storage": "localStorage.setItem('a', 'b');",
    "session": "sessionStorage.a = 1;",
    "indexeddb": "indexedDB.open('a');",
    "global-this": "globalThis.x = 1;",
    "dynamic-import": "import('https://x.y/a.js');",
    "require": "const a = require('fs');",
    "constructor-chain": "const f = (() => 1).constructor('return 1')();",
    "constructor-string": "const f = (() => 1)['constructor']('return 1')();",
    "escaped-constructor": "const f = (() => 1)['\\u0063onstructor'];",
    "template-constructor": "const f = (() => 1)[`constructor`];",
    "concat-key": "const k = 'cons' + 'tructor'; const f = (() => 1)['cons' + 'tructor'];",
    "proto": "const a = {}.__proto__;",
    "set-timeout": "setTimeout(() => 1, 5);",
    "set-interval": "setInterval(() => 1, 5);",
    "beacon": "navigator.sendBeacon('x');",
    "owner-document": "const d = ref.ownerDocument;",
    "content-window": "const w = el.contentWindow;",
    "inner-html": "el.innerHTML = '<b>x</b>';",
    "new-image": "new Image().src = 'x';",
    "async": "const f = async () => 1;",
    "await": "const f = () => await 1;",
    "while": "while (true) {}",
    "for-ever": "for (let i = 0;; i++) {}",
    "debugger": "debugger;",
    "process": "const e = process.env;",
    "proxy": "const p = new Proxy({}, {});",
    "reflect": "Reflect.ownKeys({});",
    "unicode-ident": "const a = \\u0066etch;",
}


@pytest.mark.parametrize("name", sorted(ESCAPES))
def test_escape_attempts_are_refused(name: str):
    report = check_react(wrap(ESCAPES[name]), POLICY)
    assert not report.ok, name
    assert all(v.message for v in report.violations)


JSX_ESCAPES = {
    "script": "<script>alert(1)</script>",
    "iframe": "<iframe src='#a'/>",
    "object": "<object data='#a'/>",
    "form": "<form><button>x</button></form>",
    "style-tag": "<style>{'a{}'}</style>",
    "handler-string": '<button onClick="alert(1)">x</button>',
    "handler-string-lower": '<div onclick="alert(1)">x</div>',
    "dangerous-html": "<div dangerouslySetInnerHTML={{ __html: 'x' }} />",
    "srcdoc": "<div srcDoc='x' />",
    "ref": "<div ref={r} />",
    "classname": "<div className='a' />",
    "js-href": "<a href='javascript:alert(1)'>x</a>",
    "entity-href": "<a href='&#106;avascript:alert(1)'>x</a>",
    "external-href": "<a href='https://evil.example/x'>x</a>",
    "href-expr": "<a href={u}>x</a>",
    "img-external": "<img src='https://evil.example/a.png' />",
    "img-protocol-relative": "<img src='//evil.example/a.png' />",
    "style-string": "<div style='color:red' />",
    "unknown-tag": "<blink>x</blink>",
    "unknown-component": "<Chart />",
    "unimported-component": "<Stat />",
    "svg-hex": "<svg><rect fill='#ff0000' /></svg>",
    "svg-rgb": "<svg><rect stroke='rgb(1,2,3)' /></svg>",
    "video": "<video />",
}


@pytest.mark.parametrize("name", sorted(JSX_ESCAPES))
def test_jsx_escape_attempts_are_refused(name: str):
    report = check_react(wrap(f"return <Card>{JSX_ESCAPES[name]}</Card>;"), POLICY)
    assert not report.ok, name


STYLE_BAD = {
    "hex": "{ color: '#ff0000' }",
    "rgb": "{ background: 'rgb(1, 2, 3)' }",
    "hsl": "{ backgroundColor: 'hsl(10 20% 30%)' }",
    "named": "{ color: 'red' }",
    "px": "{ padding: '12px' }",
    "number": "{ margin: 8 }",
    "rem": "{ fontSize: '1.2rem' }",
    "border": "{ border: '1px solid var(--text)' }",
    "template-px": "{ width: `${w}px` }",
    "unknown-token": "{ color: 'var(--nope)' }",
    "shadow": "{ boxShadow: '0 0 4px #000' }",
    "css-url": "{ background: 'url(https://x.y/a.png)' }",
}


@pytest.mark.parametrize("name", sorted(STYLE_BAD))
def test_style_values_must_be_tokens(name: str):
    report = check_react(
        wrap(f"return <Card><div style={{{STYLE_BAD[name]}}} /></Card>;"), POLICY
    )
    assert not report.ok, name


IMPORT_BAD = {
    "other-module": "import axios from 'axios';",
    "relative": "import x from './x';",
    "url": "import x from 'https://cdn.example/x.js';",
    "react-dom": "import { createPortal } from 'react-dom';",
    "react-star": "import * as R from 'react';",
    "bad-hook": "import { useLayoutEffect } from 'react';",
    "bad-component": "import { Modal } from '@design-system';",
    "ds-star": "import * as DS from '@design-system';",
    "reexport": "export * from 'react';",
}


@pytest.mark.parametrize("name", sorted(IMPORT_BAD))
def test_imports_are_limited(name: str):
    assert not check_react(wrap("return <Card/>;", IMPORT_BAD[name]), POLICY).ok, name


def test_no_default_export_is_refused():
    assert "react_export" in rules(
        "import { Card } from '@design-system';\nconst a = <Card/>;"
    )


def test_size_and_complexity_limits():
    big = wrap("return <Card>" + "<div/>" * 300 + "</Card>;")
    assert "react_complexity" in rules(big)
    assert "react_size" in rules("x" * 30_000)
    deep = wrap("return " + "<div>" * 30 + "</div>" * 30 + ";")
    assert "react_complexity" in rules(deep)


def test_syntax_error_is_reported_with_a_line():
    report = check_react("export default function C() { return <div>; }", POLICY)
    assert report.violations[0].rule == "react_syntax"


def test_all_violations_are_reported_together():
    report = check_react(
        wrap("fetch('x'); const w = window; return <script/>;"), POLICY
    )
    assert len(report.violations) >= 3


def test_legit_lookalikes_are_not_refused():
    source = wrap(
        "const label = 'with a window of time, do it'; const top5 = [1];"
        "const o = { top: 0, left: 0, width: '100%', flex: 1 };"
        "const r = /a\\/b/.test('a/b');"
        "return <Card><div style={o}>{label} http-like text, 1px in prose {top5[0]}</div></Card>;"
    )
    assert check_react(source, POLICY).ok


def test_empty_policy_still_runs_without_a_design_system():
    # no declared tokens: unknown token names cannot be judged, other rules still apply
    def bare(body: str) -> str:
        return f"export default function C() {{ {body} }}"

    assert check_react(
        bare("return <div style={{ color: 'var(--x)' }} />;"), ReactPolicy()
    ).ok
    assert not check_react(
        bare("return <div style={{ color: '#fff' }} />;"), ReactPolicy()
    ).ok


CHART_POLICY = policy_for(["Card", "BarChart"], ["text", "space-2"])


def _chart(tag: str) -> str:
    return (
        "import { Card, BarChart } from '@design-system';\n"
        "export default function C() {\n"
        f'  return <Card title="Top">{tag}</Card>;\n'
        "}\n"
    )


def test_a_data_prop_on_a_design_system_component_is_allowed():
    tag = '<BarChart data={[{ label: "a", value: 1 }]} />'
    assert check_react(_chart(tag), CHART_POLICY).ok


@pytest.mark.parametrize(
    "tag",
    [
        '<object data="https://evil.example/x"></object>',
        "<object data={u}></object>",
        '<BarChart href="https://evil.example/x" />',
    ],
)
def test_a_data_or_link_attribute_on_an_element_is_still_refused(tag):
    report = check_react(_chart(tag), CHART_POLICY)
    assert not report.ok
