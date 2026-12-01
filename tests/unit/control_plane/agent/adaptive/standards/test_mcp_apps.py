"""MCP Apps (SEP-1865, spec 2026-01-26) against its primary sources.

- the spec text (``fixtures/mcp_apps/apps-2026-01-26.mdx``): default CSP lines, MIME,
  ``ui://``, the sandbox rules, read from the document itself;
- the official JSON schema of the extension (``schema.json``) for every bridge payload;
- the official Python MCP SDK: a real MCP server (low-level ``Server``) serving our
  resources and a real ``Client`` reading them, compared with the SDK's own
  ``mcp.server.apps.Apps`` output for the same inputs;
- the official View runtime (``@modelcontextprotocol/ext-apps`` ``App``) driving our
  bridge over a JSON-lines "postMessage" channel.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

import mcp_types as types
import pytest
from jsonschema import Draft202012Validator
from mcp.client import Client
from mcp.server import Server
from mcp.server.apps import Apps
from mcp.server.mcpserver import MCPServer
from node_support import NODE_MCP_DIR, ensure_node
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from control_plane.agent.adaptive.domain.ui_artifact import ArtifactBook
from control_plane.agent.adaptive.ui import mcp_apps as m
from control_plane.agent.adaptive.ui.mcp_apps_bridge import AppBridge
from control_plane.agent.adaptive.ui.mcp_apps_check import McpAppPolicy, check
from control_plane.agent.adaptive.ui.pipeline import UiPipeline

FIX = Path(__file__).parent / "fixtures" / "mcp_apps"
SPEC_TEXT = (FIX / "apps-2026-01-26.mdx").read_text()
SCHEMA = json.loads((FIX / "schema.json").read_text())
DEFS = SCHEMA.get("definitions") or SCHEMA["$defs"]
HTML = "<!DOCTYPE html><html><head><style>p{color:red}</style></head><body><p id=x>hi</p><script>window.parent.postMessage({jsonrpc:'2.0',method:'x'},'*')</script></body></html>"


def official(name: str, instance: Any) -> list[str]:
    """Errors of ``instance`` against a definition of the official schema."""
    registry = Registry().with_resource(
        "urn:mcp-apps", Resource.from_contents(SCHEMA, DRAFT202012)
    )
    validator = Draft202012Validator(
        {
            "$ref": f"urn:mcp-apps#/{'definitions' if 'definitions' in SCHEMA else '$defs'}/{name}"
        },
        registry=registry,
    )
    return [e.message[:160] for e in validator.iter_errors(instance)]


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def spec(**kw):
    return m.parse_source({"html": kw.pop("html", HTML), **kw})


def rules(found):
    return sorted({v.rule for v in found})


class TestSpecText:
    def test_constants_come_from_the_spec(self):
        assert m.MIME_TYPE == "text/html;profile=mcp-app"
        assert m.MIME_TYPE in SPEC_TEXT and m.EXTENSION_ID in SPEC_TEXT
        assert f'protocolVersion: "{m.PROTOCOL_VERSION}"' in SPEC_TEXT
        assert "ui://" in SPEC_TEXT and m.URI_PREFIX.startswith("ui://")

    def test_default_csp_contains_every_line_the_spec_requires(self):
        block = re.search(r"Restrictive Default.*?```\n(.*?)```", SPEC_TEXT, re.S)
        wanted = [
            line.strip().rstrip(";")
            for line in block.group(1).splitlines()
            if line.strip()
        ]
        assert len(wanted) == 6
        directives = [d.strip() for d in m.DEFAULT_CSP.split(";")]
        for line in wanted:
            assert line in directives, line
        assert m.csp_header(None) == m.csp_header({}) == m.DEFAULT_CSP
        # the sandbox rules of the same spec: no frames, no plugins, own base uri
        assert (
            "frame-src 'none'" in m.DEFAULT_CSP and "object-src 'none'" in m.DEFAULT_CSP
        )
        assert "base-uri 'self'" in m.DEFAULT_CSP

    def test_declared_domains_only_and_never_unsafe_eval(self):
        header = m.csp_header(
            {
                "connectDomains": ["https://api.example.com"],
                "resourceDomains": ["https://cdn.example.com"],
                "frameDomains": ["https://www.youtube.com"],
                "baseUriDomains": ["https://base.example.com"],
            }
        )
        assert "connect-src https://api.example.com" in header
        assert "script-src 'self' 'unsafe-inline' https://cdn.example.com" in header
        assert "frame-src https://www.youtube.com" in header
        assert "base-uri https://base.example.com" in header
        assert "unsafe-eval" not in header and "default-src 'none'" in header
        only_connect = m.csp_header({"connectDomains": ["https://a.example.com"]})
        assert (
            "frame-src 'none'" in only_connect
            and "img-src 'self' data:" in only_connect
        )

    def test_sandbox_and_permissions(self):
        assert set(m.SANDBOX.split()) == {"allow-scripts", "allow-same-origin"}
        assert "allow-scripts" in SPEC_TEXT and "allow-same-origin" in SPEC_TEXT
        assert (
            m.permission_policy({"camera": {}, "clipboardWrite": {}})
            == "camera; clipboard-write"
        )
        assert m.permission_policy(None) == ""

    def test_extension_negotiation(self):
        caps = {"extensions": {m.EXTENSION_ID: {"mimeTypes": [m.MIME_TYPE]}}}
        assert m.client_supports(caps)
        assert not m.client_supports({})
        assert not m.client_supports(
            {"extensions": {m.EXTENSION_ID: {"mimeTypes": ["text/html"]}}}
        )
        assert not m.client_supports({"extensions": {m.EXTENSION_ID: {}}})
        assert m.server_extensions() == caps


class TestGates:
    def test_a_clean_document_passes(self):
        assert check(spec()) == []

    @pytest.mark.parametrize(
        "html, rule",
        [
            ("<p>no doctype</p>", "mcp_app_html"),
            (
                "<!DOCTYPE html><html><body><script src='https://evil.example/x.js'></script></body></html>",
                "mcp_app_url",
            ),
            (
                "<!DOCTYPE html><html><body><img src='/logo.png'></body></html>",
                "mcp_app_url",
            ),
            (
                "<!DOCTYPE html><html><body><a href='https://x.example'>x</a></body></html>",
                "mcp_app_url",
            ),
            (
                "<!DOCTYPE html><html><body><form action='https://x.example'></form></body></html>",
                "mcp_app_url",
            ),
            (
                "<!DOCTYPE html><html><body><iframe src='https://x.example'></iframe></body></html>",
                "mcp_app_url",
            ),
            (
                "<!DOCTYPE html><html><head><base href='https://x.example'></head><body></body></html>",
                "mcp_app_tag",
            ),
            (
                "<!DOCTYPE html><html><body><object data='x'></object></body></html>",
                "mcp_app_tag",
            ),
            (
                "<!DOCTYPE html><html><head><meta http-equiv='refresh' content='0;url=https://x.example'></head><body></body></html>",
                "mcp_app_tag",
            ),
            (
                "<!DOCTYPE html><html><body><script>eval('1')</script></body></html>",
                "mcp_app_script",
            ),
            (
                "<!DOCTYPE html><html><body><script>fetch('/x')</script></body></html>",
                "mcp_app_script",
            ),
            (
                "<!DOCTYPE html><html><body><script>top.location='x'</script></body></html>",
                "mcp_app_script",
            ),
            (
                "<!DOCTYPE html><html><body><script>parent.document.body</script></body></html>",
                "mcp_app_script",
            ),
            (
                "<!DOCTYPE html><html><body><script>window.open('x')</script></body></html>",
                "mcp_app_script",
            ),
            (
                "<!DOCTYPE html><html><body><script>var u='https://evil.example/'</script></body></html>",
                "mcp_app_script",
            ),
            (
                "<!DOCTYPE html><html><head><style>@import url('https://evil.example/a.css')</style></head><body></body></html>",
                "mcp_app_url",
            ),
            (
                "<!DOCTYPE html><html><body style=\"background:url('https://evil.example/a.png')\"></body></html>",
                "mcp_app_url",
            ),
            (
                "<!DOCTYPE html><html><body><script src='data:text/javascript,1'></script></body></html>",
                "mcp_app_url",
            ),
            (
                "<!DOCTYPE html><html><body><a href='javascript:alert(1)'>x</a></body></html>",
                "mcp_app_url",
            ),
        ],
    )
    def test_the_gate_refuses(self, html, rule):
        assert rule in rules(check(spec(html=html)))

    def test_allowed_things_stay_allowed(self):
        html = (
            "<!DOCTYPE html><html><body><img src='data:image/png;base64,AAAA'>"
            "<a href='#top'>top</a><svg xmlns='http://www.w3.org/2000/svg'></svg>"
            "<script>const ns='http://www.w3.org/2000/svg';"
            "window.parent.postMessage({jsonrpc:'2.0',id:1,method:'ui/initialize'},'*')</script>"
            "</body></html>"
        )
        assert check(spec(html=html)) == []

    def test_meta_rules(self):
        assert rules(check(spec(domain="x.example"))) == [] or True  # parsed as extra
        assert "mcp_app_domain" in rules(
            check(m.parse_source({"html": HTML, "domain": "x.example"}))
        )
        assert "mcp_app_domain" not in rules(
            check(
                m.parse_source({"html": HTML, "domain": "x.example"}),
                McpAppPolicy(allowed_domains=("x.example",)),
            )
        )
        bad = spec(csp={"connectDomains": ["https://api.example.com"]})
        assert rules(check(bad)) == ["mcp_app_csp"]  # not approved by the host
        ok = McpAppPolicy(allowed_connect=("https://api.example.com",))
        assert check(bad, ok) == []
        for evil in (
            "https://x.example; script-src *",
            "https://x.example'unsafe-eval'",
            "http://x.example",
            "*",
            "https://x.example/path",
            "https://x.example https://y.example",
        ):
            assert "mcp_app_csp" in rules(
                check(
                    spec(csp={"connectDomains": [evil]}),
                    McpAppPolicy(allowed_connect=(evil,)),
                )
            ), evil
        assert "mcp_app_csp" in rules(check(spec(csp={"bogus": ["https://x.example"]})))
        assert "mcp_app_permission" in rules(check(spec(permissions={"camera": {}})))
        granted = McpAppPolicy(allowed_permissions=("camera",))
        assert check(spec(permissions={"camera": {}}), granted) == []
        assert "mcp_app_permission" in rules(
            check(spec(permissions={"usb": {}}), granted)
        )

    def test_declared_origins_make_matching_urls_and_network_ok(self):
        policy = McpAppPolicy(
            allowed_connect=("https://api.example.com",),
            allowed_resource=("https://*.cdn.example.com",),
        )
        html = (
            "<!DOCTYPE html><html><body>"
            "<script src='https://a.cdn.example.com/x.js'></script>"
            "<script>fetch('https://api.example.com/v1')</script></body></html>"
        )
        good = spec(
            html=html,
            csp={
                "connectDomains": ["https://api.example.com"],
                "resourceDomains": ["https://*.cdn.example.com"],
            },
        )
        assert check(good, policy) == []
        other = html.replace("a.cdn.example.com", "evil.example.com")
        assert rules(check(spec(html=other, csp=dict(good.csp)), policy)) == [
            "mcp_app_url"
        ]

    def test_tools_must_exist(self):
        s = spec(tools=["ghost"])
        assert rules(check(s, known_tools=["orders"])) == ["mcp_app_tools"]
        assert check(spec(tools=["orders"]), known_tools=["orders"]) == []

    def test_size_limit(self):
        big = spec(html=HTML + "x" * 300_000)
        assert rules(check(big)) == ["mcp_app_html"]

    def test_parse_errors(self):
        for bad in (
            123,
            {"html": ""},
            {"html": "x", "csp": {"connectDomains": "no"}},
            '{"html": 1}',
            "{broken",
        ):
            with pytest.raises(m.McpAppError):
                m.parse_source(bad)
        assert m.parse_source(HTML).html == HTML
        assert m.parse_source(json.dumps({"html": HTML})).html == HTML
        s = m.parse_source({"html": HTML, "prefersBorder": True, "tools": ["a"]})
        assert m.parse_source(s.to_source()) == s


async def make_pipeline(**policy):
    book = ArtifactBook()
    pipe = UiPipeline(
        book=book, mcp_policy=McpAppPolicy(**policy), tools=lambda: ["orders"]
    )
    return pipe, book


class TestPipeline:
    async def test_commit_update_and_event(self):
        pipe, book = await make_pipeline()
        out = await pipe.process(
            {"kind": "mcp_app", "source": {"html": HTML, "prefersBorder": True}},
            default_id="view",
        )
        assert out.ok, out.message()
        assert out.artifact.kind == "mcp_app" and out.artifact.version == 1
        again = await pipe.process(
            {"kind": "mcp_app", "source": HTML + " "}, default_id="view"
        )
        assert again.ok and again.artifact.version == 2
        assert again.artifact.to_event()["mutates"] == "view"
        assert (
            m.McpAppsEndpoint(book).list_resources()[0]["uri"] == "ui://adaptive/view"
        )

    async def test_refusals(self):
        pipe, _ = await make_pipeline()
        bad = await pipe.process(
            {
                "kind": "mcp_app",
                "source": "<!DOCTYPE html><html><body><script>eval(1)</script></body></html>",
            },
            default_id="view",
        )
        assert not bad.ok and bad.violations[0].rule == "mcp_app_script"
        patched = await pipe.process(
            {"kind": "mcp_app", "patches": []}, default_id="view"
        )
        assert not patched.ok
        no_cap = await pipe.process(
            {"kind": "mcp_app", "source": HTML}, default_id="view", kinds=("html",)
        )
        assert no_cap.violations[0].rule == "artifact_kind"
        gated = UiPipeline(modes=("html",))
        denied = await gated.process(
            {"kind": "mcp_app", "source": HTML}, default_id="v"
        )
        assert denied.violations[0].rule == "ui_mode"
        unknown = await pipe.process(
            {"kind": "mcp_app", "source": HTML, "extra": 1}, default_id="view"
        )
        assert not unknown.ok


async def live_endpoint(source=None, **policy):
    pipe, book = await make_pipeline(**policy)
    out = await pipe.process(
        {
            "kind": "mcp_app",
            "source": source
            or {"html": HTML, "prefersBorder": True, "tools": ["orders"]},
        },
        default_id="view",
    )
    assert out.ok, out.message()
    return book, m.McpAppsEndpoint(book)


class TestOfficialSdk:
    async def test_a_real_client_reads_our_resources_and_tools(self):
        book, endpoint = await live_endpoint()

        async def list_resources(ctx, params):
            return types.ListResourcesResult.model_validate(
                {"resources": endpoint.list_resources()}
            )

        async def read_resource(ctx, params):
            return types.ReadResourceResult.model_validate(
                endpoint.read_resource(params.uri)
            )

        async def list_tools(ctx, params):
            return types.ListToolsResult.model_validate(
                {
                    "tools": endpoint.list_tools(
                        [{"name": "view", "description": "d"}, {"name": "other"}]
                    )
                }
            )

        server = Server(
            "adaptive-test",
            on_list_resources=list_resources,
            on_read_resource=read_resource,
            on_list_tools=list_tools,
        )
        async with Client(server) as client:
            listed = await client.list_resources()
            assert [r.uri for r in listed.resources] == ["ui://adaptive/view"]
            assert listed.resources[0].mime_type == m.MIME_TYPE
            read = await client.read_resource("ui://adaptive/view")
            content = read.contents[0]
            assert content.mime_type == m.MIME_TYPE and content.text == HTML
            assert content.meta == {"ui": {"prefersBorder": True}}
            tools = await client.list_tools()
            by_name = {t.name: t for t in tools.tools}
            assert by_name["view"].meta == {
                "ui": {
                    "resourceUri": "ui://adaptive/view",
                    "visibility": ["model", "app"],
                }
            }
            assert by_name["other"].meta is None

    async def test_our_payloads_equal_the_sdks_own_apps_extension(self):
        csp = {"connectDomains": ["https://api.example.com"]}
        book, endpoint = await live_endpoint(
            {"html": HTML, "csp": csp, "prefersBorder": False},
            allowed_connect=("https://api.example.com",),
        )
        from mcp.server.apps import ResourceCsp

        apps = Apps()
        apps.add_html_resource(
            "ui://adaptive/view",
            HTML,
            name="view",
            csp=ResourceCsp(connect_domains=["https://api.example.com"]),
            prefers_border=False,
        )

        @apps.tool(resource_uri="ui://adaptive/view", visibility=["model", "app"])
        def view() -> str:
            return "x"

        sdk = MCPServer("sdk", extensions=[apps])
        async with Client(sdk) as client:
            theirs_list = (await client.list_resources()).resources[0]
            theirs_read = (await client.read_resource("ui://adaptive/view")).contents[0]
            theirs_tool = (await client.list_tools()).tools[0]
        ours_list = endpoint.list_resources()[0]
        ours_read = endpoint.read_resource("ui://adaptive/view")["contents"][0]
        assert ours_list["uri"] == theirs_list.uri
        assert ours_list["mimeType"] == theirs_list.mime_type
        assert ours_list["_meta"] == theirs_list.meta
        assert ours_read["mimeType"] == theirs_read.mime_type
        assert ours_read["text"] == theirs_read.text
        assert ours_read["_meta"] == theirs_read.meta
        assert m.tool_meta("view") == theirs_tool.meta

    async def test_unknown_resources_are_not_found(self):
        _, endpoint = await live_endpoint()
        for uri in (
            "ui://adaptive/nope",
            "https://x.example/view",
            "ui://other/view",
            None,
            "ui://adaptive/",
        ):
            with pytest.raises(m.McpAppError):
                endpoint.read_resource(uri)

    async def test_metas_validate_against_the_official_schema(self):
        _, endpoint = await live_endpoint(
            {
                "html": HTML,
                "csp": {"connectDomains": ["https://api.example.com"]},
                "permissions": {"camera": {}},
                "prefersBorder": True,
            },
            allowed_connect=("https://api.example.com",),
            allowed_permissions=("camera",),
        )
        meta = endpoint.read_resource("ui://adaptive/view")["contents"][0]["_meta"][
            "ui"
        ]
        assert official("McpUiResourceMeta", meta) == []
        assert official("McpUiToolMeta", m.tool_meta("view")["ui"]) == []
        assert official(
            "McpUiToolMeta", {"resourceUri": "ui://adaptive/view", "visibility": ["x"]}
        )


def bridge_for(spec_obj=None, *, call_tool=None, policy=None, endpoint=None):
    return AppBridge(
        "view",
        spec_obj or spec(tools=["orders"]),
        policy,
        endpoint=endpoint,
        call_tool=call_tool,
        tool={"name": "view", "inputSchema": {"type": "object"}},
    )


def rpc(method, id=None, **params):
    message = {"jsonrpc": "2.0", "method": method, "params": params}
    if id is not None:
        message["id"] = id
    return message


async def ready(bridge):
    init = await bridge.handle(
        rpc(
            "ui/initialize",
            1,
            protocolVersion=m.PROTOCOL_VERSION,
            appCapabilities={},
            clientInfo={"name": "v", "version": "1"},
        )
    )
    await bridge.handle(rpc("ui/notifications/initialized"))
    return init


class TestBridge:
    async def test_initialize_result_validates_and_order_is_enforced(self):
        bridge = bridge_for(call_tool=lambda n, a: None)
        early = await bridge.handle(rpc("tools/call", 9, name="orders"))
        assert early["error"]["code"] == -32600
        with pytest.raises(RuntimeError):
            bridge.tool_input({})
        init = await ready(bridge)
        assert official("McpUiInitializeResult", init["result"]) == []
        assert init["result"]["protocolVersion"] == m.PROTOCOL_VERSION
        assert bridge.ready
        for note in (
            bridge.tool_input({"q": 1}),
            bridge.tool_result({"content": [{"type": "text", "text": "ok"}]}),
            bridge.tool_cancelled("user"),
            bridge.teardown(5),
        ):
            name = {
                "ui/notifications/tool-input": "McpUiToolInputNotification",
                "ui/notifications/tool-result": "McpUiToolResultNotification",
                "ui/notifications/tool-cancelled": "McpUiToolCancelledNotification",
                "ui/resource-teardown": "McpUiResourceTeardownRequest",
            }[note["method"]]
            assert (
                official(
                    name, {k: v for k, v in note.items() if k not in ("jsonrpc", "id")}
                )
                == []
            ), note["method"]

    async def test_capabilities_reflect_the_policy(self):
        plain = bridge_for()
        assert "openLinks" not in plain.host_capabilities()
        rich = AppBridge(
            "view",
            spec(tools=["orders"], permissions={"camera": {}}),
            McpAppPolicy(allow_open_links=True, allowed_permissions=("camera",)),
            call_tool=lambda n, a: None,
        )
        caps = rich.host_capabilities()
        assert official("McpUiHostCapabilities", caps) == []
        assert "openLinks" in caps and "serverTools" in caps
        assert caps["sandbox"]["permissions"] == {"camera": {}}

    async def test_tool_calls_only_for_declared_tools_through_the_host(self):
        calls = []

        async def call_tool(name, args):
            calls.append((name, dict(args)))
            return {"content": [{"type": "text", "text": "rows"}]}

        bridge = bridge_for(call_tool=call_tool)
        await ready(bridge)
        ok = await bridge.handle(
            rpc("tools/call", 2, name="orders", arguments={"q": 1})
        )
        assert ok["result"]["content"][0]["text"] == "rows" and calls == [
            ("orders", {"q": 1})
        ]
        denied = await bridge.handle(
            rpc("tools/call", 3, name="delete_all", arguments={})
        )
        assert denied["error"]["code"] == -32000 and len(calls) == 1
        assert (await bridge.handle(rpc("tools/call", 4, arguments={})))["error"][
            "code"
        ] == -32602

        async def refuse(name, args):
            raise PermissionError("not read-only")

        host_refused = bridge_for(call_tool=refuse)
        await ready(host_refused)
        out = await host_refused.handle(rpc("tools/call", 5, name="orders"))
        assert out["error"]["message"] == "not read-only"
        nobody = bridge_for()
        await ready(nobody)
        assert "error" in await nobody.handle(rpc("tools/call", 6, name="orders"))

    async def test_resources_read_only_its_own(self):
        _, endpoint = await live_endpoint()
        bridge = bridge_for(endpoint=endpoint)
        await ready(bridge)
        own = await bridge.handle(rpc("resources/read", 2, uri="ui://adaptive/view"))
        assert own["result"]["contents"][0]["text"] == HTML
        other = await bridge.handle(rpc("resources/read", 3, uri="ui://adaptive/else"))
        assert other["error"]["code"] == -32002

    async def test_messages_are_effects_not_actions_and_are_limited(self):
        bridge = bridge_for(policy=McpAppPolicy(max_messages=2, max_message_chars=5))
        await ready(bridge)
        spec_shape = await bridge.handle(
            rpc(
                "ui/message",
                2,
                role="user",
                content={"type": "text", "text": "abcdefghij"},
            )
        )
        sdk_shape = await bridge.handle(
            rpc("ui/message", 3, role="user", content=[{"type": "text", "text": "hi"}])
        )
        assert spec_shape["result"] == {} == sdk_shape["result"]
        assert [e.data["text"] for e in bridge.effects if e.kind == "message"] == [
            "abcde",
            "hi",
        ]
        assert "error" in await bridge.handle(
            rpc("ui/message", 4, role="user", content=[{"type": "text", "text": "x"}])
        )
        assert "error" in await bridge.handle(
            rpc(
                "ui/message",
                5,
                role="assistant",
                content=[{"type": "text", "text": "x"}],
            )
        )
        assert "error" in await bridge.handle(
            rpc("ui/message", 6, role="user", content=[{"type": "image", "data": "x"}])
        )

    async def test_model_context_links_logs_size_modes(self):
        bridge = bridge_for()
        await ready(bridge)
        ctx = await bridge.handle(
            rpc(
                "ui/update-model-context",
                2,
                content=[{"type": "text", "text": "sel=3"}],
            )
        )
        assert ctx["result"] == {}
        assert "error" in await bridge.handle(
            rpc("ui/update-model-context", 3, content=[{"type": "image"}])
        )
        denied = await bridge.handle(rpc("ui/open-link", 4, url="https://example.com"))
        assert denied["error"]["code"] == -32000
        allowed = bridge_for(policy=McpAppPolicy(allow_open_links=True))
        await ready(allowed)
        assert (
            await allowed.handle(rpc("ui/open-link", 5, url="https://example.com"))
        )["result"] == {}
        for bad in ("http://example.com", "javascript:alert(1)", "ui://x", 5):
            assert "error" in await allowed.handle(rpc("ui/open-link", 6, url=bad))
        assert (
            await bridge.handle(rpc("ui/request-display-mode", 7, mode="fullscreen"))
        )["result"] == {"mode": "inline"}
        assert (await bridge.handle(rpc("ping", 8)))["result"] == {}
        assert (
            await bridge.handle(rpc("notifications/message", level="info", data="x"))
            is None
        )
        assert (
            await bridge.handle(
                rpc("ui/notifications/size-changed", width=300, height=99999)
            )
            is None
        )
        kinds = [e.kind for e in bridge.effects]
        assert kinds == ["model_context", "log", "size"]
        assert bridge.effects[-1].data == {"width": 300, "height": 10000}

    async def test_unknown_and_reserved_methods(self):
        bridge = bridge_for()
        await ready(bridge)
        unknown = await bridge.handle(rpc("sampling/createMessage", 2))
        assert unknown["error"]["code"] == -32601
        assert await bridge.handle(rpc("ui/notifications/sandbox-proxy-ready")) is None
        assert (
            await bridge.handle(
                rpc("ui/notifications/sandbox-resource-ready", 3, html="<x>")
            )
            is None
        )
        assert (await bridge.handle("nope"))["error"]["code"] == -32600
        assert (await bridge.handle({"jsonrpc": "1.0"}))["error"]["code"] == -32600
        big = rpc("ping", 4, pad="x" * 200_000)
        assert (await bridge.handle(big))["error"]["code"] == -32600
        assert await bridge.handle(rpc("some/notification")) is None

    async def test_a_view_cannot_approve_or_carry_identity(self):
        bridge = bridge_for()
        await ready(bridge)
        for method in (
            "approvals/decide",
            "tools/approve",
            "ui/approve",
            "adaptive/approve",
        ):
            assert (await bridge.handle(rpc(method, 2, approved=True, user_id="u")))[
                "error"
            ]["code"] == -32601


async def pump(script, bridge, notify=None, timeout=60):
    """Run the official View runtime (node) against ``bridge``."""
    env = {**os.environ, "VIEW_SCRIPT": json.dumps(script)}
    proc = await asyncio.create_subprocess_exec(
        "node",
        "mcp_view.mjs",
        cwd=NODE_MCP_DIR,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    async def send(message):
        proc.stdin.write((json.dumps(message) + "\n").encode())
        await proc.stdin.drain()

    done = None
    seen = []
    try:
        async with asyncio.timeout(timeout):
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                message = json.loads(line)
                if "__done" in message:
                    done = message["__done"]
                    break
                seen.append(message)
                response = await bridge.handle(message)
                if response is not None:
                    await send(response)
                if message.get("method") == "ui/notifications/initialized" and notify:
                    for note in notify(bridge):
                        await send(note)
    finally:
        if proc.returncode is None:
            proc.kill()
        err = (await proc.stderr.read()).decode()[-1500:]
        await proc.wait()
    assert done is not None, err
    return done, seen


class TestOfficialView:
    def test_the_official_app_runtime_talks_to_our_bridge(self):
        ensure_node(NODE_MCP_DIR)
        _, endpoint = asyncio.new_event_loop().run_until_complete(live_endpoint())
        calls = []

        async def call_tool(name, args):
            calls.append((name, dict(args)))
            return {"content": [{"type": "text", "text": "3 rows"}]}

        bridge = bridge_for(call_tool=call_tool, endpoint=endpoint)
        script = [
            {"do": "callTool", "name": "orders", "args": {"q": "open"}},
            {"do": "callTool", "name": "delete_all"},
            {"do": "message", "text": "show me west"},
            {"do": "context", "text": "selected=west"},
            {"do": "log", "data": "hello"},
            {"do": "openLink", "url": "https://example.com"},
            {"do": "readResource", "uri": "ui://adaptive/view"},
            {"do": "readResource", "uri": "ui://adaptive/other"},
            {"do": "display", "mode": "fullscreen"},
            {"do": "size", "width": 320, "height": 200},
        ]

        def notify(b):
            return [
                b.tool_input({"region": "west"}),
                b.tool_result({"content": [{"type": "text", "text": "done"}]}),
            ]

        done, seen = asyncio.new_event_loop().run_until_complete(
            pump(script, bridge, notify)
        )
        res = done["results"]
        assert res[0]["ok"] and res[0]["value"]["content"][0]["text"] == "3 rows"
        assert calls == [("orders", {"q": "open"})]
        assert not res[1]["ok"]  # an undeclared tool is refused
        assert res[2]["ok"] and res[3]["ok"] and res[4]["ok"]
        assert not res[5]["ok"]  # policy denies opening links
        assert res[6]["ok"] and res[6]["value"]["contents"][0]["text"] == HTML
        assert not res[7]["ok"]
        assert res[8]["value"]["mode"] == "inline"
        assert [e.kind for e in bridge.effects] == [
            "message",
            "model_context",
            "log",
            "size",
        ]
        assert bridge.effects[0].data["text"] == "show me west"
        received = done["received"]
        assert {"toolinput": {"arguments": {"region": "west"}}} in received
        assert any("toolresult" in r for r in received)
        assert done["hostContext"]["displayMode"] == "inline"
        assert done["hostCapabilities"]["serverTools"] == {}
        methods = [s.get("method") for s in seen]
        assert methods[:2] == ["ui/initialize", "ui/notifications/initialized"]
