// A real AG-UI client (@ag-ui/client HttpAgent, the official TypeScript client) run
// against an HTTP endpoint that streams our events. The client verifies the event
// sequence itself (RUN_STARTED first, bracketed messages and tool calls, nothing after
// the run ends) and applies state/activity/messages events like a frontend would.
// stdin: {url, threadId, state, messages, runs: [{resume?: {id: {status, payload}}}]}
// stdout: {runs: [{events, state, messages, pendingInterrupts, error}]}
import { HttpAgent, buildResumeArray } from "@ag-ui/client";

let raw = "";
for await (const chunk of process.stdin) raw += chunk;
const cfg = JSON.parse(raw);

const agent = new HttpAgent({
  url: cfg.url,
  threadId: cfg.threadId ?? "thread-1",
  initialMessages: cfg.messages ?? [],
  initialState: cfg.state ?? {},
});

const out = [];
for (const [index, run] of cfg.runs.entries()) {
  const events = [];
  let error = null;
  const subscriber = {
    onEvent: ({ event }) => {
      events.push(event.type);
    },
    onRunFailed: ({ error: e }) => {
      error = String(e?.message ?? e);
    },
  };
  const params = { runId: `run-${index + 1}` };
  if (run.resume) {
    params.resume = buildResumeArray(agent.pendingInterrupts, run.resume);
  }
  try {
    await agent.runAgent(params, subscriber);
  } catch (e) {
    error = error ?? String(e?.message ?? e);
  }
  out.push({
    events,
    state: JSON.parse(JSON.stringify(agent.state ?? null)),
    messages: JSON.parse(JSON.stringify(agent.messages ?? [])),
    pendingInterrupts: JSON.parse(JSON.stringify(agent.pendingInterrupts ?? [])),
    error,
  });
}
process.stdout.write(JSON.stringify({ runs: out }));
process.exit(0);
