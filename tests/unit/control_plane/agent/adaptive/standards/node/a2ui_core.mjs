// Runs A2UI messages through the official TypeScript core (@a2ui/web_core
// MessageProcessor), headless: no browser, no DOM. stdin: {catalog, messages}.
// stdout: {errors: [...], surfaces: {id: {root, components, data}}}.
import { Catalog, MessageProcessor } from "@a2ui/web_core";

let raw = "";
for await (const chunk of process.stdin) raw += chunk;
const { catalog: doc, messages } = JSON.parse(raw);

const catalog = Catalog.fromJson(doc, "1.0");
const processor = new MessageProcessor([catalog], async () => {});
const errors = [];
for (const message of messages) {
  const found = processor.processMessagesWithErrors(message);
  for (const error of found) errors.push(error);
}

const surfaces = {};
for (const [id, surface] of processor.model.surfacesMap ?? []) {
  const components = {};
  for (const [cid, comp] of surface.componentsModel.entries) {
    components[cid] = comp.properties ?? comp.props ?? null;
  }
  surfaces[id] = {
    root: surface.rootId ?? null,
    components,
    data: surface.dataModel?.get ? surface.dataModel.get("/") : null,
  };
}
process.stdout.write(JSON.stringify({ errors, surfaces }));
