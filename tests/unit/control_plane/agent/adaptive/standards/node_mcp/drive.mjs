// Drives the reference MCP Apps host in REAL headless Chromium (playwright-core).
// stdin: {hostUrl, steps: [...]}; stdout: {results, console, pageErrors}.
// Steps run in order, each yields a result entry:
//   {op:"open", sid}                  host.open(sid) (sandbox proxy, resource-ready, handshake)
//   {op:"notify", kind, params}       host.notify(...)
//   {op:"teardown", reason?}          host.teardown(...)
//   {op:"click", selector}            click inside the View's iframe
//   {op:"fill", selector, value}      type into an input inside the View
//   {op:"text", selector}             innerText inside the View
//   {op:"view", expr}                 evaluate a JS expression inside the View's frame
//   {op:"host", expr}                 evaluate a JS expression in the host page
//   {op:"waitText", selector, contains, timeout?}  wait until the View text contains a string
//   {op:"rect"}                       bounding box of the host's iframe and slot class
//   {op:"effects"}                    the effects the bridge recorded
//   {op:"sleep", ms}
import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const input = JSON.parse(fs.readFileSync(0, "utf8"));

function executable() {
  if (process.env.CHROMIUM_PATH) return process.env.CHROMIUM_PATH;
  const root = path.join(os.homedir(), "Library/Caches/ms-playwright");
  const found = [];
  if (fs.existsSync(root)) {
    for (const dir of fs.readdirSync(root).filter((d) => d.startsWith("chromium_headless_shell-")).sort().reverse()) {
      for (const sub of fs.readdirSync(path.join(root, dir))) {
        const exe = path.join(root, dir, sub, "chrome-headless-shell");
        if (fs.existsSync(exe)) found.push(exe);
      }
    }
  }
  return found[0];
}

const browser = await chromium.launch({ executablePath: executable(), headless: true });
const page = await browser.newPage({ viewport: { width: 1000, height: 700 } });
const consoleLog = [];
const pageErrors = [];
page.on("console", (m) => consoleLog.push({ type: m.type(), text: m.text().slice(0, 400) }));
page.on("pageerror", (e) => pageErrors.push(String(e).slice(0, 300)));

function viewFrame() {
  // host page > sandbox proxy frame > about:srcdoc View
  return page.frames().find((f) => f.url() === "about:srcdoc");
}

const results = [];
try {
  await page.goto(input.hostUrl);
  for (const step of input.steps) {
    try {
      let value = null;
      switch (step.op) {
        case "open":
          value = await page.evaluate((sid) => window.host.open(sid), step.sid);
          break;
        case "notify":
          value = await page.evaluate(([k, p]) => window.host.notify(k, p), [step.kind, step.params ?? {}]);
          break;
        case "teardown":
          value = await page.evaluate((r) => window.host.teardown(r), step.reason ?? null);
          break;
        case "click":
          await viewFrame().click(step.selector, { timeout: 5000 });
          break;
        case "fill":
          await viewFrame().fill(step.selector, step.value, { timeout: 5000 });
          break;
        case "text":
          value = await viewFrame().innerText(step.selector, { timeout: 5000 });
          break;
        case "view":
          value = await viewFrame().evaluate(step.expr);
          break;
        case "host":
          value = await page.evaluate(step.expr);
          break;
        case "waitText": {
          const deadline = Date.now() + (step.timeout ?? 6000);
          for (;;) {
            const text = await viewFrame().innerText(step.selector, { timeout: 2000 }).catch(() => "");
            if (text.includes(step.contains)) { value = text; break; }
            if (Date.now() > deadline) throw new Error(`text ${JSON.stringify(step.contains)} not seen, last ${JSON.stringify(text.slice(0, 120))}`);
            await new Promise((r) => setTimeout(r, 100));
          }
          break;
        }
        case "rect":
          value = await page.evaluate(() => {
            const f = document.querySelector("#slot iframe");
            const r = f ? f.getBoundingClientRect() : null;
            return { slot: document.getElementById("slot").className, rect: r && { w: Math.round(r.width), h: Math.round(r.height), x: Math.round(r.x), y: Math.round(r.y) }, vw: innerWidth, vh: innerHeight };
          });
          break;
        case "effects":
          value = await page.evaluate(() => window.host.effects());
          break;
        case "sleep":
          await new Promise((r) => setTimeout(r, step.ms));
          break;
        default:
          throw new Error(`unknown op ${step.op}`);
      }
      results.push({ ok: true, value });
    } catch (error) {
      results.push({ ok: false, error: String(error?.message ?? error).slice(0, 500) });
    }
  }
  const hostLog = await page.evaluate(() => ({ log: window.hostLog, links: window.openedLinks }));
  process.stdout.write(JSON.stringify({ results, console: consoleLog, pageErrors, hostLog }));
} finally {
  await browser.close();
}
