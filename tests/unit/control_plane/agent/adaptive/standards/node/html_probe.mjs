// Loads a generated MCP App document in jsdom with scripts enabled (no network, no
// browser) and reports what happened: script errors, visible text, and the JSON-RPC
// messages it posted to its parent. stdin: {html}. stdout: {errors, text, messages}.
import { JSDOM, VirtualConsole } from "jsdom";

let raw = "";
for await (const chunk of process.stdin) raw += chunk;
const { html } = JSON.parse(raw);

const errors = [];
const messages = [];
const virtualConsole = new VirtualConsole();
virtualConsole.on("jsdomError", (e) => errors.push(String(e.message ?? e).slice(0, 300)));
virtualConsole.on("error", (e) => errors.push(String(e).slice(0, 300)));

const dom = new JSDOM(html, {
  runScripts: "dangerously",
  pretendToBeVisual: true,
  virtualConsole,
  beforeParse(window) {
    const parent = { postMessage: (m) => messages.push(m) };
    Object.defineProperty(window, "parent", { value: parent, configurable: true });
    window.ResizeObserver = class {
      observe() {}
      disconnect() {}
    };
  },
});
await new Promise((r) => setTimeout(r, 300));
process.stdout.write(
  JSON.stringify({
    errors,
    text: dom.window.document.body?.textContent?.replace(/\s+/g, " ").trim().slice(0, 400) ?? "",
    messages,
  }),
);
process.exit(0);
