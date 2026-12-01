"""``PlaywrightProbe``: a ``RenderProbe`` over headless Chromium.

One browser at a time (an in-process lock plus a file lock shared with the other
engineers' runs: harness-next's ``browser-lock.sh`` rule), no network (every
request the page makes is recorded and aborted, so an external fetch shows up as
a finding instead of a leak), a fresh browser per probe so nothing leaks between
artifacts. Playwright is imported lazily: it is an optional dependency, and with
it missing the gate degrades to static checks (see ``QualityGate``).

Page contract for ``react`` artifacts: the probe inlines ``runtime_js`` (the
frontend's bundle: React, the transpiler and the design-system component
library) which must define ``window.__adaptive.mount({kind, source}, rootEl)``
returning a promise that settles once the first render is committed. For
``html`` the probe sets ``root.innerHTML`` itself. Design tokens are CSS
variables on ``:root``; the page background and text color come from the tokens
named in ``BACKGROUND_TOKENS`` / ``TEXT_TOKENS`` when the design system has them.
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import tempfile
from typing import Any, Optional

from control_plane.agent.adaptive.ui.quality import ProbeInput, RenderReport

BACKGROUND_TOKENS = ("background", "bg", "surface", "canvas", "color-background")
TEXT_TOKENS = ("text", "foreground", "fg", "text-primary", "color-text")
VIEWPORT_HEIGHT = 800
EGRESS_KILL_ARGS = [
    "--proxy-server=http://127.0.0.1:9",
    "--proxy-bypass-list=<-loopback>",
    "--host-resolver-rules=MAP * ~NOTFOUND",
    "--disable-webrtc",
]

_SKELETON = (
    "<!doctype html><html><head><meta charset='utf-8'>"
    "<meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<style>html,body{margin:0;padding:0}body{font-family:system-ui,sans-serif}"
    "</style></head><body><div id='root'></div></body></html>"
)

_INIT = """
window.__shift = 0;
try {
  new PerformanceObserver((list) => {
    for (const e of list.getEntries()) if (!e.hadRecentInput) window.__shift += e.value;
  }).observe({type: 'layout-shift', buffered: true});
} catch (e) {}
"""

_METRICS = r"""
() => {
  const root = document.getElementById('root');
  const text = (root.innerText || '').trim();
  const words = text ? text.split(/\s+/).length : 0;
  const de = document.documentElement;
  const vw = de.clientWidth;
  let overflow = de.scrollWidth > vw + 1;
  const clipped = (el) => {
    for (let a = el.parentElement; a && a !== document.body; a = a.parentElement) {
      if (getComputedStyle(a).overflowX !== 'visible') return true;
    }
    return false;
  };
  if (!overflow) {
    for (const el of root.querySelectorAll('*')) {
      const r = el.getBoundingClientRect();
      if (r.width > 0 && (r.right > vw + 1 || r.left < -1) && !clipped(el)) { overflow = true; break; }
    }
  }
  const literal = /#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(/;
  let literalColors = 0;
  for (const el of root.querySelectorAll('*')) {
    const style = el.getAttribute('style') || '';
    const paint = (el.getAttribute('fill') || '') + (el.getAttribute('stroke') || '');
    if (literal.test(style) || literal.test(paint)) literalColors++;
  }
  const parse = (c) => {
    const m = c.match(/rgba?\(([^)]+)\)/);
    if (!m) return null;
    const p = m[1].split(/[ ,/]+/).filter(Boolean).map(Number);
    return {r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1};
  };
  const lum = (c) => {
    const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
  };
  const over = (top, under) => {
    const a = top.a + under.a * (1 - top.a);
    if (a === 0) return {r: 0, g: 0, b: 0, a: 0};
    const mix = (x, y) => (x * top.a + y * under.a * (1 - top.a)) / a;
    return {r: mix(top.r, under.r), g: mix(top.g, under.g), b: mix(top.b, under.b), a};
  };
  const low = [];
  const seen = new Set();
  for (const el of root.querySelectorAll('*')) {
    if (low.length >= 5) break;
    const own = Array.from(el.childNodes).filter((n) => n.nodeType === 3 && n.textContent.trim());
    if (!own.length) continue;
    const cs = getComputedStyle(el);
    const rect = el.getBoundingClientRect();
    if (cs.visibility === 'hidden' || cs.display === 'none' || rect.width === 0 || rect.height === 0) continue;
    let layers = [], opacity = 1, unknown = false;
    for (let a = el; a; a = a.parentElement) {
      const s = getComputedStyle(a);
      opacity *= parseFloat(s.opacity);
      if (s.backgroundImage !== 'none') { unknown = true; break; }
      const bg = parse(s.backgroundColor);
      if (bg && bg.a > 0) layers.push(bg);
    }
    if (unknown) continue;
    let bg = {r: 255, g: 255, b: 255, a: 1};
    for (let i = layers.length - 1; i >= 0; i--) bg = over(layers[i], bg);
    let fg = parse(cs.color);
    if (!fg) continue;
    fg = {...fg, a: fg.a * opacity};
    const mixed = over(fg, bg);
    const l1 = Math.max(lum(mixed), lum(bg)), l2 = Math.min(lum(mixed), lum(bg));
    const ratio = (l1 + 0.05) / (l2 + 0.05);
    const size = parseFloat(cs.fontSize), bold = parseInt(cs.fontWeight, 10) >= 700;
    const need = size >= 24 || (size >= 18.66 && bold) ? 3 : 4.5;
    if (ratio < need) {
      const label = own[0].textContent.trim().slice(0, 24);
      if (!seen.has(label)) { seen.add(label); low.push(`"${label}" ${ratio.toFixed(1)}:1 (needs ${need}:1)`); }
    }
  }
  return {textChars: text.length, words, overflow, height: Math.ceil(root.getBoundingClientRect().height),
          literalColors, low, shift: window.__shift || 0};
}
"""


class PlaywrightProbe:
    """Callable ``RenderProbe``. ``runtime_js`` is the frontend bundle for
    ``react`` artifacts (see the module docstring)."""

    def __init__(
        self,
        *,
        runtime_js: str = "",
        lock_path: Optional[str] = None,
        timeout_ms: int = 10_000,
        settle_ms: int = 250,
        total_timeout_s: Optional[float] = None,
    ) -> None:
        self.runtime_js = runtime_js
        self.lock_path = lock_path or os.path.join(
            tempfile.gettempdir(), "harness-browser-ui.lock"
        )
        self.timeout_ms = timeout_ms
        self.settle_ms = settle_ms
        self.total_timeout_s = total_timeout_s or (timeout_ms * 3 / 1000)
        self._lock = asyncio.Lock()

    async def __call__(self, probe: ProbeInput) -> RenderReport:
        async with self._lock:
            handle = await asyncio.to_thread(self._acquire)
            try:
                # page.evaluate has no timeout of its own: a busy loop or a
                # catastrophic regex in the card would hold the (cross-process)
                # browser lock forever. Bound the whole render.
                return await asyncio.wait_for(self._render(probe), self.total_timeout_s)
            finally:
                await asyncio.to_thread(self._release, handle)

    # ---------- the cross-process browser lock ----------

    def _acquire(self) -> Any:
        handle = open(self.lock_path, "a+")
        fcntl.flock(handle, fcntl.LOCK_EX)
        return handle

    @staticmethod
    def _release(handle: Any) -> None:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()

    # ---------- render ----------

    async def _render(self, probe: ProbeInput) -> RenderReport:
        try:
            from playwright.async_api import async_playwright
        except ImportError as error:  # optional dependency
            raise RuntimeError("playwright is not installed") from error
        errors: list[str] = []
        requests: list[str] = []
        async with async_playwright() as pw:
            # Card source is untrusted code: every route below is aborted, and
            # the browser itself has no way out (a dead proxy takes WebSockets and
            # IP literals that ``page.route`` does not see; no name resolves).
            browser = await pw.chromium.launch(args=EGRESS_KILL_ARGS)
            try:
                page = await browser.new_page(
                    viewport={"width": probe.width, "height": VIEWPORT_HEIGHT}
                )
                page.set_default_timeout(self.timeout_ms)
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on(
                    "console",
                    lambda m: (
                        errors.append(m.text)
                        if m.type == "error" and "Failed to load resource" not in m.text
                        else None
                    ),
                )

                async def block(route: Any) -> None:
                    requests.append(route.request.url)
                    await route.abort()

                await page.route("**/*", block)
                await page.add_init_script(_INIT)
                await page.set_content(_SKELETON)
                await self._theme(page, probe)
                rendered = await self._mount(page, probe, errors)
                if not rendered:
                    return RenderReport(False, errors=tuple(errors[:5]))
                await page.wait_for_timeout(self.settle_ms)
                metrics = await page.evaluate(_METRICS)
                shot = await page.screenshot(full_page=True)
                return RenderReport(
                    rendered=True,
                    text_chars=metrics["textChars"],
                    words=metrics["words"],
                    overflow_x=metrics["overflow"],
                    content_height=metrics["height"],
                    errors=tuple(errors[:5]),
                    external_requests=tuple(requests[:5]),
                    literal_colors=metrics["literalColors"],
                    low_contrast=tuple(metrics["low"]),
                    layout_shift=float(metrics["shift"]),
                    screenshot=shot,
                )
            finally:
                await browser.close()

    @staticmethod
    async def _theme(page: Any, probe: ProbeInput) -> None:
        await page.evaluate(
            """([tokens, bgNames, fgNames]) => {
              const root = document.documentElement;
              for (const [k, v] of Object.entries(tokens)) root.style.setProperty('--' + k, v);
              const pick = (names) => names.find((n) => n in tokens);
              const bg = pick(bgNames), fg = pick(fgNames);
              if (bg) document.body.style.background = `var(--${bg})`;
              if (fg) document.body.style.color = `var(--${fg})`;
            }""",
            [dict(probe.tokens), list(BACKGROUND_TOKENS), list(TEXT_TOKENS)],
        )

    async def _mount(self, page: Any, probe: ProbeInput, errors: list[str]) -> bool:
        try:
            if probe.kind == "html":
                await page.evaluate(
                    "(s) => { document.getElementById('root').innerHTML = s; }",
                    probe.source,
                )
                return True
            if not self.runtime_js:
                errors.append("no react runtime bundle configured for the probe")
                return False
            await page.add_script_tag(content=self.runtime_js)
            await page.evaluate(
                "async (a) => { await window.__adaptive.mount(a, document.getElementById('root')); }",
                {"kind": probe.kind, "source": probe.source},
            )
            return True
        except Exception as error:  # compile or render failure: the reason
            errors.append(
                str(error).splitlines()[0][:300] if str(error) else repr(error)
            )
            return False


__all__ = ["BACKGROUND_TOKENS", "PlaywrightProbe", "TEXT_TOKENS"]
