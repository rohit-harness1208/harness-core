// Renders A2UI v1.0 messages with the official React renderer (@a2ui/react) and the
// official basic catalog inside jsdom (a headless DOM, not a browser).
// stdin: {messages, click?: "<button text>"}. stdout: {html, errors, actions}.
import { JSDOM } from "jsdom";

const dom = new JSDOM("<!doctype html><html><body><div id=root></div></body></html>", {
  pretendToBeVisual: true,
});
// jsdom has no constructable stylesheets; the renderer's elements only adopt them.
class CSSStyleSheet {
  replaceSync() {}
  replace() {
    return Promise.resolve(this);
  }
}
dom.window.CSSStyleSheet = CSSStyleSheet;
globalThis.CSSStyleSheet = CSSStyleSheet;
for (const key of ["window", "document", "HTMLElement", "customElements", "Node", "navigator", "Event", "CustomEvent"]) {
  Object.defineProperty(globalThis, key, {
    value: dom.window[key] ?? dom.window,
    configurable: true,
    writable: true,
  });
}
globalThis.IS_REACT_ACT_ENVIRONMENT = true;

const React = (await import("react")).default;
const { createRoot } = await import("react-dom/client");
const { act } = React;
const { MessageProcessor } = await import("@a2ui/web_core");
const { basicCatalog } = await import("@a2ui/web_core/catalogs/basic/v1");
const { A2uiSurface } = await import("@a2ui/react");

let raw = "";
for await (const chunk of process.stdin) raw += chunk;
const { messages, click } = JSON.parse(raw);

const actions = [];
const processor = new MessageProcessor([basicCatalog], async (a) => {
  actions.push(a);
});
const errors = [];
const container = dom.window.document.getElementById("root");
const root = createRoot(container);

async function draw() {
  const surfaces = Array.from(processor.model.surfacesMap.values());
  await act(async () => {
    root.render(
      React.createElement(
        "div",
        null,
        surfaces.map((surface) =>
          React.createElement(A2uiSurface, { key: surface.id, surface }),
        ),
      ),
    );
  });
}

for (const message of messages) {
  for (const error of processor.processMessagesWithErrors(message)) errors.push(error);
  await draw();
}
if (click) {
  const button = Array.from(container.querySelectorAll("button, [role=button]")).find((el) =>
    el.textContent.includes(click),
  );
  if (button) {
    await act(async () => {
      button.click();
    });
  }
}
process.stdout.write(
  JSON.stringify({ html: container.innerHTML, text: container.textContent, errors, actions }),
);
process.exit(0);
