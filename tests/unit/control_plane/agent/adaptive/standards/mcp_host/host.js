// MCP Apps reference HOST (browser half). Origin = this page; the View runs behind a sandbox
// proxy on ANOTHER origin (spec: "The Host and the Sandbox MUST have different origins").
// Policy decisions are the Python server's (AppBridge): this page moves messages, renders
// the iframe with the spec's attributes and applies the effects the bridge reports
// (size, display mode, links).
(function () {
  var cfg = window.HOST_CONFIG; // {sandboxOrigin}
  var slot = document.getElementById("slot");
  var frame = null, sid = null, session = null, origin = cfg.sandboxOrigin;
  var waiters = {}; // JSON-RPC id -> resolve (responses from the View)
  var initialized = null, proxyReady = null;
  window.hostLog = [];
  window.openedLinks = [];
  function log(dir, m) { window.hostLog.push({ dir: dir, m: m }); }
  function post(m) { log("host->view", m); frame.contentWindow.postMessage(m, origin); }
  async function api(path, body) {
    var r = await fetch(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body || {}) });
    return r.json();
  }
  async function applyEffects(effects) {
    for (var e of effects) {
      if (e.kind === "size") {
        if (e.data.height != null) frame.style.height = e.data.height + "px";
        if (e.data.width != null) frame.style.width = e.data.width + "px";
      } else if (e.kind === "open_link") {
        window.openedLinks.push(e.data.url); // a real host: window.open(url, "_blank", "noopener")
      } else if (e.kind === "display_mode") {
        slot.className = e.data.mode === "inline" ? "" : e.data.mode;
        var n = await api("/api/notify", { sid: sid, kind: "host_context_changed", params: { displayMode: e.data.mode } });
        post(n.message);
      }
    }
  }
  window.addEventListener("message", async function (event) {
    if (!frame || event.source !== frame.contentWindow) return; // only OUR proxy
    if (event.origin !== origin) return;
    var m = event.data;
    log("view->host", m);
    if (m && m.method === "ui/notifications/sandbox-proxy-ready") { proxyReady && proxyReady(); return; }
    if (m && m.id !== undefined && !m.method) { // a response to a host request (teardown)
      var w = waiters[m.id]; if (w) { delete waiters[m.id]; w(m); } return;
    }
    var out = await api("/api/rpc", { sid: sid, message: m });
    if (out.response) post(out.response);
    await applyEffects(out.effects || []);
    if (m && m.method === "ui/notifications/initialized" && initialized) initialized();
  });
  window.host = {
    async open(id) {
      sid = id;
      session = await (await fetch("/api/session/" + id)).json();
      slot.innerHTML = ""; slot.className = "";
      frame = document.createElement("iframe");
      frame.setAttribute("sandbox", "allow-scripts allow-same-origin");
      if (session.allow) frame.setAttribute("allow", session.allow);
      var ready = new Promise(function (r) { proxyReady = r; });
      var inited = new Promise(function (r) { initialized = r; });
      // spec: `domain` is the View's dedicated sandbox origin (host-defined format); this
      // host maps it to a hostname served by the sandbox server (Chromium resolves *.localhost)
      origin = session.domain ? "http://" + session.domain + ":" + cfg.sandboxPort : cfg.sandboxOrigin;
      frame.src = origin + "/sandbox.html?host=" + encodeURIComponent(location.origin) +
        "&csp=" + encodeURIComponent(JSON.stringify(session.csp || {}));
      slot.appendChild(frame);
      await ready;
      post({ jsonrpc: "2.0", method: "ui/notifications/sandbox-resource-ready",
             params: { html: session.html, sandbox: session.sandbox, allow: session.allow, csp: session.csp, permissions: session.permissions } });
      await Promise.race([inited, new Promise(function (_, rej) { setTimeout(function () { rej(new Error("view never sent initialized")); }, 8000); })]);
      return { origin: origin, sandbox: session.sandbox, allow: session.allow, prefersBorder: session.prefersBorder, domain: session.domain };
    },
    async notify(kind, params) {
      var n = await api("/api/notify", { sid: sid, kind: kind, params: params || {} });
      if (n.error) throw new Error(n.error);
      post(n.message);
    },
    async teardown(reason) {
      var id = "td-" + Date.now();
      var n = await api("/api/notify", { sid: sid, kind: "teardown", params: { id: id, reason: reason || null } });
      var wait = new Promise(function (r) { waiters[id] = r; });
      post(n.message);
      var response = await Promise.race([wait, new Promise(function (r) { setTimeout(function () { r({ timeout: true }); }, 4000); })]);
      slot.innerHTML = ""; frame = null;
      return response;
    },
    async effects() { return (await fetch("/api/effects/" + sid)).json(); },
  };
})();
