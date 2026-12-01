// The OFFICIAL MCP Apps View runtime (@modelcontextprotocol/ext-apps `App`) driving our
// host bridge. The "postMessage" channel is JSON lines on stdio: lines the View sends go
// to stdout, lines the host sends arrive on stdin. A script of View actions comes in the
// VIEW_SCRIPT environment variable; the outcome is the last stdout line ({"__done": ...}).
import { App } from "@modelcontextprotocol/ext-apps";
import readline from "node:readline";

const script = JSON.parse(process.env.VIEW_SCRIPT ?? "[]");

class StdioTransport {
  onmessage;
  onclose;
  onerror;
  async start() {
    this.rl = readline.createInterface({ input: process.stdin });
    this.rl.on("line", (line) => {
      if (line.trim()) this.onmessage?.(JSON.parse(line));
    });
  }
  async send(message) {
    process.stdout.write(JSON.stringify(message) + "\n");
  }
  async close() {
    this.rl?.close();
    this.onclose?.();
  }
}

const received = [];
const app = new App({ name: "adaptive-test-view", version: "1.0.0" }, {}, { autoResize: false });
app.ontoolinput = (params) => received.push({ toolinput: params });
app.ontoolresult = (params) => received.push({ toolresult: params });
app.ontoolcancelled = (params) => received.push({ toolcancelled: params });
app.onteardown = async (params) => {
  received.push({ teardown: params });
  return {};
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
await app.connect(new StdioTransport());
await sleep(300);

const results = [];
for (const step of script) {
  try {
    let value;
    switch (step.do) {
      case "callTool":
        value = await app.callServerTool({ name: step.name, arguments: step.args ?? {} });
        break;
      case "message":
        value = await app.sendMessage({
          role: "user",
          content: [{ type: "text", text: step.text }],
        });
        break;
      case "log":
        value = await app.sendLog({ level: "info", data: step.data });
        break;
      case "context":
        value = await app.updateModelContext({
          content: [{ type: "text", text: step.text }],
        });
        break;
      case "openLink":
        value = await app.openLink({ url: step.url });
        break;
      case "readResource":
        value = await app.readServerResource({ uri: step.uri });
        break;
      case "display":
        value = await app.requestDisplayMode({ mode: step.mode });
        break;
      case "size":
        value = await app.sendSizeChanged({ width: step.width, height: step.height });
        break;
      default:
        throw new Error(`unknown step ${step.do}`);
    }
    results.push({ ok: true, value: value ?? null });
  } catch (error) {
    results.push({ ok: false, error: String(error?.message ?? error) });
  }
}
await sleep(300);
process.stdout.write(
  JSON.stringify({
    __done: {
      results,
      received,
      hostCapabilities: app.getHostCapabilities() ?? null,
      hostContext: app.getHostContext() ?? null,
    },
  }) + "\n",
);
process.exit(0);
