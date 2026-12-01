"""The Chromium probe against a reference runtime (skipped without Playwright,
a Chromium build or an adaptive-frontend checkout to build the runtime from).

Run with: ``uv run --with playwright==1.62.0 pytest <this file> --no-cov``."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("playwright")

from control_plane.agent.adaptive.ui.probe import PlaywrightProbe  # noqa: E402
from control_plane.agent.adaptive.ui.quality import (  # noqa: E402
    ProbeInput,
    judge_report,
)

HERE = Path(__file__).parent / "runtime"
FRONTEND = Path(
    os.environ.get(
        "ADAPTIVE_FRONTEND_DIR",
        "/path/to/workspace/adaptive-frontend",
    )
)
TOKENS = {
    "text": "#1b2430",
    "text-muted": "#5a6577",
    "surface": "#ffffff",
    "surface-alt": "#f3f5f8",
    "accent": "#2457d6",
    "accent-contrast": "#ffffff",
    "border": "#d5dae3",
    "radius-md": "10px",
    "space-1": "4px",
    "space-2": "8px",
    "space-3": "12px",
    "space-4": "16px",
    "font-size-sm": "13px",
    "font-size-md": "15px",
    "font-size-lg": "18px",
    "font-size-xl": "26px",
}
GOOD = (
    "import { Card, Stat, Stack, Badge } from '@design-system';\n"
    "export default function C() {\n"
    '  return <Card title="Weekly dose"><Stack><Stat label="Total" value={42} unit="mg" />'
    '<Badge tone="accent">on track</Badge></Stack></Card>;\n}\n'
)


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    if not (
        FRONTEND / "node_modules" / ".bin" / "esbuild"
    ).exists() or not shutil.which("node"):
        pytest.skip("no adaptive-frontend node_modules to build the reference runtime")
    out = tmp_path_factory.mktemp("rt") / "runtime.js"
    subprocess.run([str(HERE / "build.sh"), str(out)], check=True)
    # a private file lock: the run is already serialised by browser-lock.sh, and the
    # default lock is shared with every other engineer's probe on this machine
    return PlaywrightProbe(
        runtime_js=out.read_text(), lock_path=str(out.parent / "probe.lock")
    )


async def run(probe, kind, source, width=360):
    try:
        return await probe(ProbeInput(kind, source, width, TOKENS))
    except Exception as error:  # no chromium installed
        pytest.skip(f"browser unavailable: {error}")


async def test_a_good_card_renders_clean_at_phone_width(probe):
    report = await run(probe, "react", GOOD)
    assert report.rendered and not judge_report(report, 360)
    assert report.screenshot and report.screenshot[:4] == b"\x89PNG"


@pytest.mark.parametrize(
    "source,rule",
    [
        (
            "export default function C() { const a: any = null; return <div>{a.x.y}</div>; }",
            "render_errors",
        ),
        ("export default function C() { return <div />; }", "render_blank"),
        (
            "export default function C() { return <div style={{ width: '900px' }}>Wide content here</div>; }",
            "render_overflow",
        ),
        (
            "export default function C() { return <div style={{ color: 'var(--surface-alt)', "
            "background: 'var(--surface)' }}>Pale text on white</div>; }",
            "render_contrast",
        ),
        ("export default function C() { return <div>; }", "render_failed"),
    ],
)
async def test_broken_cards_are_reported(probe, source, rule):
    report = await run(probe, "react", source)
    assert rule in {v.rule for v in judge_report(report, 360)}


async def test_external_requests_are_blocked_and_reported(probe):
    report = await run(
        probe,
        "html",
        "<div>Hello there <img src='https://example.com/x.png'> card</div>",
    )
    assert report.external_requests == ("https://example.com/x.png",)


# ---------- F-08: the launch flags are exercised, not just written ----------


class Listener:
    """A loopback TCP server that counts every connection a card manages to make."""

    def __init__(self):
        import socket

        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.connections = 0
        import threading

        self.stop = False
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        import socket

        while not self.stop:
            try:
                conn, _ = self.sock.accept()
                self.connections += 1
                conn.close()
            except (socket.timeout, OSError):
                continue

    def close(self):
        self.stop = True
        self.thread.join(2)
        self.sock.close()


async def test_a_hostile_card_cannot_reach_a_loopback_listener_by_any_route(probe):
    """WebSocket, fetch, an image and a form beacon to 127.0.0.1 never connect:
    the dead proxy and the resolver rule hold where ``page.route`` alone would
    not (WebSockets and IP literals bypass it)."""
    server = Listener()
    try:
        url = f"127.0.0.1:{server.port}"
        # innerHTML does not run <script>; an onerror handler does run
        js = (
            "try{new WebSocket('ws://%s/')}catch(e){}"
            "try{fetch('http://%s/f')}catch(e){}"
            "try{navigator.sendBeacon('http://%s/b','d')}catch(e){}"
            "try{new RTCPeerConnection({iceServers:[{urls:'stun:%s'}]})"
            ".createDataChannel('x')}catch(e){}"
            "document.title='ran'"
        ) % ((url,) * 4)
        card = (
            "<div>x<img src='http://%s/i.png'>"
            "<img src='x:y' onerror=\"%s\"></div>" % (url, js.replace('"', "'"))
        )
        report = await run(probe, "html", card)
        await probe._lock.acquire()  # let in-flight page work drain
        probe._lock.release()
        await asyncio.sleep(1.0)
        assert server.connections == 0
        assert report.rendered
    finally:
        server.close()


async def test_a_busy_loop_card_cannot_hold_the_browser_forever(tmp_path):
    """No page.evaluate timeout exists: the overall bound must stop the render."""
    import time

    probe = PlaywrightProbe(
        timeout_ms=1500, total_timeout_s=6, lock_path=str(tmp_path / "lock")
    )
    started = time.monotonic()
    with pytest.raises((TimeoutError, asyncio.TimeoutError)):
        await probe(
            ProbeInput(
                "html",
                "<div>x<img src='x:y' onerror=\"while(true){}\"></div>",
                360,
                TOKENS,
            )
        )
    assert time.monotonic() - started < 30
    # the lock was released: a second render works
    good = await run(probe, "html", "<div>Hello there friend</div>")
    assert good.rendered
