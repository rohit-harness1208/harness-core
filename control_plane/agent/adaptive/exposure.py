"""Active tool versions as ``BaseTool``s, rebuilt only when the catalog moves.

- ``ForgeTool``: the one visible meta-tool, ``tool``.
- ``AdaptiveTool``: one active version as a normal harness tool. Its declared
  needs are filled by the injector (argument ``_ctx_<need>``), so the model
  never supplies identity; the call is recorded before it runs and its result
  after (``Recorder``).
- ``Toolbelt``: the loop's tool source. Each round it reports a ``token``
  (the active versions' hashes) and the tools in a stable order: the meta-tool, the
  session's own tools, then created tools by name. A tool created in round N
  is therefore bound in round N+1 and the prompt prefix only changes when the
  catalog does.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import (
    Any,
    Awaitable,
    Callable,
    Hashable,
    Mapping,
    Optional,
    Protocol,
    Sequence,
)

from control_plane.agent.adaptive.domain.callctx import CURRENT_CALL_ID
from control_plane.agent.adaptive.domain.capability import op_class_of
from control_plane.agent.adaptive.domain.events import ToolCall, ToolResult
from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.shaping import clean_fields
from control_plane.agent.adaptive.domain.tool import (
    ToolState,
    ToolVersion,
    VersionStatus,
)
from control_plane.agent.adaptive.forge import OPS, READ_OPS, Forge
from control_plane.agent.adaptive.gate.policy import CTX_PREFIX
from control_plane.agent.adaptive.invoker import Invoker
from control_plane.agent.adaptive.ports import ToolStore
from control_plane.agent.adaptive.recorder import Recorder
from control_plane.agent.tools.base import BaseTool
from control_plane.agent.tools.spec import ToolSpec

#: version states that mean "this version served the model at some point"
SERVED = frozenset(
    {VersionStatus.ACTIVE, VersionStatus.DEPRECATED, VersionStatus.DELETED}
)
FORGE_NAME = "tool"
#: a catalog bigger than this is not handed over up front (it would be re-sent
#: every round); the model asks for what it needs with ``list(query=...)``
PRELOAD_MAX_TOOLS = 30
PRELOAD_MAX_CHARS = 8000
#: up to this many tools (and this many chars of code in all) the catalog also
#: carries their code
PRELOAD_CODE_TOOLS = 3
PRELOAD_CODE_CHARS = 3000
#: failure kinds that mean "the tool's own code is wrong": the reply carries the
#: code (when it is not huge), so fixing it needs no ``read`` round
CODE_FAULTS = frozenset({"exception"})
SHOW_CODE_MAX = 6000
FORGE_DESCRIPTION = (
    "Create, inspect and change the tools you can use. Everything beyond answering "
    "in text (showing a card, computing, formatting, remembering a procedure) is a "
    "tool you build here. ops: list (catalog), read (code, schema, history), create, "
    "update (a new version; send only changed fields), delete, test, rollback. "
    "A new tool must carry tests and is active only if they pass; it is callable "
    "from your next step. Results are JSON: on failure read error.violations and "
    "error.hint and fix exactly those."
)
FORGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": list(OPS)},
        "name": {
            "type": "string",
            "description": "tool name: lowercase, digits, underscores",
        },
        "version": {
            "type": "integer",
            "description": "a version number (read, test, rollback)",
        },
        "reason": {"type": "string", "description": "why (kept in the history)"},
        "query": {"type": "string", "description": "list: filter by name or summary"},
        "include_deleted": {"type": "boolean"},
        "description": {
            "type": "string",
            "description": "what the tool does and when to use it",
        },
        "args_schema": {
            "type": "object",
            "description": "JSON schema of the tool's arguments (type object, properties, required)",
        },
        "code": {
            "type": "string",
            "description": "Python module defining def run(args, ctx) -> {'context': str, 'extra_kwargs': dict}",
        },
        "needs": {
            "type": "array",
            "items": {"type": "string"},
            "description": "session values the tool needs in ctx (e.g. user, tenant)",
        },
        "capabilities": {
            "type": "array",
            "items": {"type": "string"},
            "description": "e.g. ['ui.html'] to return an html_card; compute is implied. "
            "A tool that reaches an external system also needs 'io.mediated' "
            "(+ 'secrets.read' if it names a credential, + 'write.external' if "
            "it writes) and waits for a person's approval before it can run",
        },
        "io": {
            "type": "object",
            "description": "external access, only with capability io.mediated: "
            "{hosts: [host], credential: <credential NAME, never a value>, "
            "operations: [{name, method, path: '/x/{id}', write?, readback?: "
            "{path, contains: [..], absence_proves?}}], fixtures: [{method, path, "
            "status, body}]}. The code calls ctx['io'].request(method, path, "
            "query=, body=) and gets {status, body, outcome}; fixtures answer "
            "the declared tests (no network). Never put a secret anywhere.",
        },
        "tests": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "args": {"type": "object"},
                    "expect": {
                        "type": "object",
                        "description": "any of: context (exact), contains, not_contains, extra_kwargs (subset)",
                    },
                    "ctx": {"type": "object"},
                },
                "required": ["name", "args", "expect"],
            },
            "description": "declared checks run before the tool can serve",
        },
    },
    "required": ["op"],
}


RETURN_FIELDS = "return_fields"
RETURN_FIELDS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "string"},
    "description": "optional: field paths to return (e.g. 'items[].name'); the rest is trimmed",
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


class ForgeTool(BaseTool):
    """The ``tool`` meta-tool (identity comes from the scope, never the model)."""

    name = FORGE_NAME

    def __init__(self, forge: Forge) -> None:
        self.forge = forge
        #: ``name -> the active created tool`` (set by the ``Toolbelt``); lets a
        #: call made through ``tool`` instead of by name still run (see ``run``)
        self.resolve: Optional[Callable[[str], Awaitable[Optional[BaseTool]]]] = None
        schema = FORGE_SCHEMA
        if not forge.writes:  # discovery only: the model is not even offered writes
            schema = {
                **FORGE_SCHEMA,
                "properties": {
                    **FORGE_SCHEMA["properties"],
                    "op": {"type": "string", "enum": list(READ_OPS)},
                },
            }
        description = FORGE_DESCRIPTION
        extension = getattr(forge, "extension", None)  # registry-scale (off: None)
        if extension is not None:
            properties = {**schema["properties"], **extension.properties}
            if extension.ops:
                ops = [*properties["op"]["enum"], *extension.ops]
                properties["op"] = {"type": "string", "enum": ops}
            schema = {**schema, "properties": properties}
            description += extension.description
        self.spec = ToolSpec(FORGE_NAME, description, args_schema=schema)

    async def _call_through(self, args: dict[str, Any]) -> Optional[Any]:
        """A call with no ``op`` that names an active created tool is that tool
        being called by a model that did not use the function it was bound
        (seen with smaller models, every time, even after the hint). It runs
        exactly as a direct call would (same invoker, same record), and the
        reply says to call it by name."""
        name = args.get("name")
        if self.resolve is None or args.get("op") is not None:
            return None
        if not isinstance(name, str):
            return None
        target = await self.resolve(name)
        if target is None:
            return None
        inner = {k: v for k, v in args.items() if k != "name"}
        if isinstance(inner.get("args"), dict) and len(inner) == 1:
            inner = inner["args"]
        reply = await target.run(inner)
        reply["context"] = (
            f"{reply['context']}\n(`{name}` is its own function: call it by name, "
            "not through `tool`.)"
        )
        return reply

    async def run(self, args: dict[str, Any], config: Any = None) -> Any:
        through = await self._call_through(args)
        if through is not None:
            return through
        result = await self.forge.handle(args)
        meta: dict[str, Any] = {"op": result.get("op"), "ok": result.get("ok")}
        tool = result.get("tool")
        if isinstance(tool, Mapping):
            meta["tool"], meta["version"] = tool.get("name"), tool.get("version")
        extra: dict[str, Any] = {
            "adaptive": meta,
            "adaptive_event": await self._event_facts(args, result),
        }
        return {"context": _json(result), "extra_kwargs": extra}

    async def _event_facts(
        self, args: Mapping[str, Any], result: Mapping[str, Any]
    ) -> dict[str, Any]:
        """What the ``adaptive_tool`` stream event carries (contract v0)."""
        ok, op = bool(result.get("ok")), result.get("op")
        reason = None
        if not ok:
            error = result.get("error") or {}
            code = str(error.get("code", "error"))
            stage = error.get("stage")
            reason = f"{code}: {stage}" if stage else code
        tool = None
        if op != "list":
            named = result.get("tool")
            name = named.get("name") if isinstance(named, Mapping) else None
            tool = await self.forge.peek(name or args.get("name"), latest=not ok)
        facts: dict[str, Any] = {
            "op": op,
            "tool": tool,
            "outcome": "ok" if ok else "rejected",
            "reason": reason,
        }
        approval = result.get("approval")
        if ok and isinstance(approval, Mapping):
            # a person is asked: the wire turns this into adaptive_approval_request
            facts["approval"] = dict(approval)
        return facts


class AdaptiveTool(BaseTool):
    """One active version, callable like any harness tool."""

    def __init__(
        self,
        version: ToolVersion,
        invoker: Invoker,
        recorder: Recorder,
        revision: int = 1,
        *,
        projection: bool = False,
    ) -> None:
        self.version = version
        #: how many versions of this tool have served (>1: it was mutated)
        self.revision = revision
        self.invoker = invoker
        self.recorder = recorder
        self.name = version.name
        self.needs = {f"{CTX_PREFIX}{need}": need for need in version.needs}
        # the same declaration on voice: the injector fills what the call has
        # and drops anything the model sent under a reserved ``_ctx_`` name
        self.voice_needs = self.needs
        schema = dict(version.args_schema)
        props = schema.get("properties") or {}
        #: the model may ask for fields only (response projection; off by default)
        self.projection = projection and RETURN_FIELDS not in props
        if self.projection:
            schema = {
                **schema,
                "properties": {**props, RETURN_FIELDS: RETURN_FIELDS_SCHEMA},
            }
        self.spec = ToolSpec(version.name, version.description, args_schema=schema)

    async def run(self, args: dict[str, Any], config: Any = None) -> Any:
        version = self.version
        ctx = {n: args.get(f"{CTX_PREFIX}{n}") for n in version.needs}
        model_args = {k: v for k, v in args.items() if not k.startswith(CTX_PREFIX)}
        fields = None
        if self.projection:
            fields = clean_fields(model_args.pop(RETURN_FIELDS, None)) or None
        call_id = self.recorder.ids.new_id()
        try:
            await self.recorder.intend(
                ToolCall(
                    call_id=call_id,
                    tool=version.name,
                    version=version.number,
                    hash=version.hash,
                    args_hash=hashlib.sha256(
                        _safe_canonical(model_args).encode()
                    ).hexdigest(),
                    op_class=op_class_of(version.capability_set).value,
                    args=self.recorder.cap_args(model_args),
                )
            )
        except Exception:
            return self._failure(
                "not_recorded",
                "the call could not be recorded, so it was not run",
                "retry; if it keeps failing continue without this tool",
            )
        CURRENT_CALL_ID.set(call_id)  # the broker's audit and write ids reuse it
        result, artifact = await self.invoker.call(
            version, model_args, ctx, live=True, fields=fields
        )
        await self.recorder.record(
            ToolResult(
                call_id=call_id,
                ok=result.ok,
                summary=(result.context if result.ok else result.error.message)[:200],
                error_kind="" if result.ok else result.error.kind,
                duration_ms=result.duration_ms,
                artifact=artifact,
                output=self.recorder.cap_text(result.context if result.ok else ""),
                chars=len(result.context) if result.ok else 0,
            )
        )
        if result.ok:
            return {
                "context": result.context,
                "extra_kwargs": {
                    **result.extra_kwargs,
                    # which tool and version produced this result (stream events)
                    "adaptive_call": {
                        "tool": version.name,
                        "version": version.number,
                        "revision": self.revision,
                    },
                },
            }
        error = result.error
        runtime_fault = error.kind in CODE_FAULTS and len(version.code) <= SHOW_CODE_MAX
        key = (version.name, version.hash, error.message)
        streaks = self.recorder.failure_streaks
        streaks[key] = streaks.get(key, 0) + 1
        hint = error.hint or (
            # the code is in the reply: the model fixes it without a read round
            f"the tool's code is below: fix it with tool(op='update', "
            f"name='{version.name}', code=...) (send only what changes); roll "
            "back with op='rollback'"
            if runtime_fault
            else f"inspect it with tool(op='read', name='{version.name}') and "
            "fix it with tool(op='update', ...); roll back with op='rollback'"
        )
        if streaks[key] > 1:
            hint = (
                f"this exact call failed {streaks[key]} times with the same error; "
                "calling it again will not change that. " + hint
            )
        return self._failure(
            error.kind,
            error.message,
            hint,
            line=error.line,
            code=version.code if runtime_fault else None,
        )

    def _failure(
        self,
        kind: str,
        message: str,
        hint: str,
        line: Optional[int] = None,
        code: Optional[str] = None,
    ) -> dict[str, Any]:
        error: dict[str, Any] = {"kind": kind, "message": message, "hint": hint}
        if line is not None:
            error["line"] = line
        if code is not None:
            error["code"] = code
        body = {
            "ok": False,
            "tool": self.name,
            "version": self.version.number,
            "error": error,
        }
        return {"context": _json(body), "extra_kwargs": {}}


def _safe_canonical(value: Any) -> str:
    try:
        return canonical_json(value)
    except (TypeError, ValueError):
        return repr(value)


@dataclasses.dataclass(frozen=True)
class ToolSnapshot:
    """The tools to bind this round; ``token`` changes iff the tools do."""

    token: Hashable
    tools: tuple[BaseTool, ...]


class ExposurePolicy(Protocol):
    """Chooses (and orders) the versions bound this round from the scopes'
    catalogs, tenant first, user last. Registry-scale plugs in here; with none
    the belt binds every active tool sorted by name."""

    async def select(
        self, layers: Sequence[tuple[Scope, Mapping[str, Any]]]
    ) -> list[ToolVersion]: ...


class ToolSource(Protocol):
    async def snapshot(self) -> ToolSnapshot: ...

    async def preload(self) -> Optional[str]:
        """The JSON result of ``tool(op="list")`` when it is cheap to hand over
        before the first model call, else ``None`` (see ``Toolbelt.preload``)."""
        ...


class Toolbelt:
    def __init__(
        self,
        *,
        store: ToolStore,
        scope: Scope,
        forge_tool: BaseTool,
        invoker: Invoker,
        recorder: Recorder,
        base_tools: Sequence[BaseTool] = (),
        policy: Optional[ExposurePolicy] = None,
        projection: bool = False,
    ) -> None:
        self.policy = policy
        self.projection = projection
        self.store = store
        self.scope = scope
        self.forge_tool = forge_tool
        self.invoker = invoker
        self.recorder = recorder
        self.base_tools = tuple(base_tools)
        #: the turn's skill layer when learning is on (set by the services)
        self.skill_layer: Optional[Any] = None
        #: the turn's forge (set by the services; learning's watchdogs update tools through it)
        self.forge: Optional[Forge] = None
        self._cache: Optional[ToolSnapshot] = None
        if isinstance(forge_tool, ForgeTool):
            forge_tool.resolve = self._created

    async def _created(self, name: str) -> Optional[BaseTool]:
        """The active created tool called ``name`` (None: there is none)."""
        for tool in (await self.snapshot()).tools:
            if isinstance(tool, AdaptiveTool) and tool.name == name:
                return tool
        return None

    async def preload(self) -> Optional[str]:
        """The catalog (what ``tool(op="list")`` returns) for the start of a
        turn: a read-only prefetch that saves the model its first round.
        ``None`` when the forge cannot list or the catalog is too big to be
        worth sending every round (the model then lists with a query itself)."""
        forge = getattr(self.forge_tool, "forge", None)
        if forge is None:
            return None
        result = await forge.handle({"op": "list"})
        if not result.get("ok"):
            return None
        if result.get("count", 0) > PRELOAD_MAX_TOOLS:
            return None
        rows = result.get("tools") or []
        if 0 < len(rows) <= PRELOAD_CODE_TOOLS:
            # a small catalog also carries each tool's code: changing a tool
            # (the common reason to look at one) then needs no ``read`` round
            read = [await forge.handle({"op": "read", "name": r["name"]}) for r in rows]
            codes = [(r.get("tool") or {}).get("code") for r in read]
            if all(isinstance(c, str) for c in codes) and (
                sum(map(len, codes)) <= PRELOAD_CODE_CHARS
            ):
                result = {
                    **result,
                    "tools": [{**r, "code": c} for r, c in zip(rows, codes)],
                }
        text = _json(result)
        if len(text) > PRELOAD_MAX_CHARS:
            return None
        return text

    async def snapshot(self) -> ToolSnapshot:
        user = await self.store.load(self.scope)
        tenant = (
            await self.store.load(self.scope.tenant_scope())
            if not self.scope.is_tenant
            else None
        )
        taken = {FORGE_NAME, *(tool.name for tool in self.base_tools)}
        if self.policy is not None:
            layers = [(self.scope, user.records)]
            if tenant is not None:
                layers.insert(0, (self.scope.tenant_scope(), tenant.records))
            ordered = [
                v for v in await self.policy.select(layers) if v.name not in taken
            ]
            token = tuple((v.name, v.hash) for v in ordered)  # order matters
            if self._cache is not None and self._cache.token == token:
                return self._cache
            served = {}  # versions that served, per tool (the user's shadows the tenant's)
            for _, records in layers:
                for name, record in records.items():
                    served[name] = sum(e.status in SERVED for e in record.entries)
            created = tuple(
                AdaptiveTool(
                    v,
                    self.invoker,
                    self.recorder,
                    served.get(v.name, 1),
                    projection=self.projection,
                )
                for v in ordered
            )
            self._cache = ToolSnapshot(
                token, (self.forge_tool, *self.base_tools, *created)
            )
            return self._cache
        active: dict[str, ToolVersion] = {}
        revisions: dict[str, int] = {}
        for snapshot in (tenant, user):  # the user's tool shadows the tenant's
            if snapshot is None:
                continue
            for name, record in snapshot.records.items():
                if name in taken:
                    continue
                if record.state is ToolState.ACTIVE and record.active is not None:
                    active[name] = record.active
                    revisions[name] = sum(e.status in SERVED for e in record.entries)
                else:
                    active.pop(name, None)
        # The token is what the model is bound to (names and content hashes),
        # not the log: a rejected attempt or a test run changes nothing it sees.
        token = tuple(sorted((name, version.hash) for name, version in active.items()))
        if self._cache is not None and self._cache.token == token:
            return self._cache
        created = tuple(
            AdaptiveTool(
                active[name],
                self.invoker,
                self.recorder,
                revisions[name],
                projection=self.projection,
            )
            for name in sorted(active)
        )
        self._cache = ToolSnapshot(token, (self.forge_tool, *self.base_tools, *created))
        return self._cache


__all__ = [
    "AdaptiveTool",
    "FORGE_DESCRIPTION",
    "FORGE_NAME",
    "FORGE_SCHEMA",
    "ForgeTool",
    "ToolSnapshot",
    "ToolSource",
    "Toolbelt",
]
