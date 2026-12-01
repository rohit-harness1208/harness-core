"""The single ``tool`` meta-tool: create, read, list, update, delete, test, rollback.

Everything the agent can do beyond the loop is a tool it creates and mutates
through this one door. The forge owns the lifecycle: it builds immutable
versions, asks the gate, and appends the resulting ``tool_version`` events
atomically (optimistic on the catalog version), so a version serves only when
it passed and a failed version never replaces a working one.

Every result is a JSON-able dict ``{"ok": bool, "op": ..., ...}``. On failure
``error`` carries a stable ``code``, what failed and how to fix it, so the
model can act on it. Nothing here raises to the caller except programmer
errors: an unexpected exception becomes ``internal_error`` (fail closed).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.errors import (
    AdaptiveError,
    AlreadyExists,
    GateRejected,
    InvalidRequest,
    NotPermitted,
    ToolNotFound,
)
from control_plane.agent.adaptive.domain.events import (
    Actor,
    Event,
    ToolTested,
    ToolVersionEvent,
)
from control_plane.agent.adaptive.domain.report import GateReport
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import (
    MAX_TESTS_SUBMITTED,
    ROLLBACK_TARGETS,
    ToolRecord,
    ToolState,
    ToolTest,
    ToolVersion,
    VersionStatus,
    validate_name,
)
from control_plane.agent.adaptive.ports import Clock, Gate, IdGen, Snapshot, ToolStore
from control_plane.agent.adaptive.recorder import Recorder
from control_plane.agent.adaptive.trust.ports import ApprovalDesk

#: Per-scope budgets (what the model is bound to each round, and what the log keeps).
MAX_ACTIVE_TOOLS = 64
MAX_VERSIONS_PER_TOOL = 100

OPS = ("create", "read", "list", "update", "delete", "test", "rollback")
#: Ops that change the catalog; a read-only forge (discovery without write
#: capability) refuses them.
WRITE_OPS = frozenset({"create", "update", "delete", "rollback"})
READ_OPS = tuple(op for op in OPS if op not in WRITE_OPS)
FIELDS = (
    "description",
    "args_schema",
    "code",
    "needs",
    "capabilities",
    "tests",
    "io",
)
ALLOWED_KEYS = frozenset(
    {
        "op",
        "name",
        "version",
        "reason",
        "query",
        "include_deleted",
        *FIELDS,
    }
)
NEXT_AFTER_REJECT = (
    "fix every item under 'violations' and 'tests', then call tool again "
    "(create for a new tool, update to change an existing one)"
)
#: what to do next after a refusal, by op: a refused create installed nothing
#: (an ``update`` of it would fail: there is no version), a refused update left
#: the previous version serving
NEXT_AFTER_REJECT_BY_OP = {
    "create": "nothing was installed. Fix every item under 'violations' and "
    "'tests', then send op='create' again with the same name and the full "
    "spec (not op='update': there is no version yet)",
    "update": "the previous version still serves. Fix every item under "
    "'violations' and 'tests', then send op='update' again",
}


class Forge:
    def __init__(
        self,
        *,
        store: ToolStore,
        gate: Gate,
        scope: Scope,
        clock: Clock,
        ids: IdGen,
        recorder: Recorder,
        reserved: frozenset[str] = frozenset({"tool"}),
        writes: bool = True,
        trusted: bool = False,
        desk: Optional[ApprovalDesk] = None,
    ) -> None:
        self.desk = desk
        self.writes = writes
        #: the harness itself (seeding a tenant's starter tools) may write the
        #: tenant scope; a model never gets a trusted forge.
        self.trusted = trusted
        self.store = store
        self.gate = gate
        self.scope = scope
        self.clock = clock
        self.ids = ids
        self.recorder = recorder
        self.reserved = reserved

    # ---------- entry ----------

    async def handle(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        op = raw.get("op") if isinstance(raw, Mapping) else None
        try:
            if op not in OPS:
                raise InvalidRequest(
                    f"unknown op {op!r}",
                    hint=f"op is one of {list(OPS)}. "
                    + (
                        "`tool` only manages tools: to run one, call it by its own "
                        "name as a function (it is in your tool list once active)"
                        if op is None and isinstance(raw, Mapping) and "name" in raw
                        else ""
                    ),
                )
            if op in WRITE_OPS and not self.writes:
                raise NotPermitted(
                    f"op {op!r} is not available in this session (read-only)",
                    hint=f"you may use: {list(READ_OPS)}",
                )
            unknown = sorted(set(raw) - ALLOWED_KEYS)
            if unknown:
                raise InvalidRequest(
                    f"unknown fields {unknown}",
                    hint=f"allowed: {sorted(ALLOWED_KEYS)}. "
                    + (
                        "To run a tool call it by its own name; tests are declared "
                        "with create/update as tests=[{name, args, expect}]"
                        if {"args", "expect"} & set(unknown)
                        else ""
                    ),
                )
            result = await getattr(self, f"_{op}")(raw)
            return {"ok": True, "op": op, **result}
        except AdaptiveError as error:
            body = error.to_dict()
            if isinstance(error, GateRejected):
                body["next"] = NEXT_AFTER_REJECT_BY_OP.get(op, NEXT_AFTER_REJECT)
            return {"ok": False, "op": op, "error": body}
        except Exception as error:  # fail closed, never crash the turn
            return {
                "ok": False,
                "op": op,
                "error": {
                    "code": "internal_error",
                    "message": f"the tool store failed ({type(error).__name__})",
                    "hint": "retry once; if it persists, continue without creating tools",
                },
            }

    # ---------- helpers ----------

    @staticmethod
    def _twin(code: Any, *snapshots: Snapshot) -> Optional[str]:
        """The active tool whose code is the same as ``code`` (whitespace aside)."""
        if not isinstance(code, str) or not code.strip():
            return None
        same = "".join(code.split())
        for snapshot in snapshots:
            for record in snapshot.records.values():
                active = record.active
                if active is not None and "".join(active.code.split()) == same:
                    return record.name
        return None

    @staticmethod
    def _room_for_version(record: Optional[ToolRecord]) -> None:
        if record is not None and len(record.entries) >= MAX_VERSIONS_PER_TOOL:
            raise NotPermitted(
                f"{record.name!r} already has {len(record.entries)} versions "
                f"(the limit is {MAX_VERSIONS_PER_TOOL})",
                hint="roll back to a working version, or create a fresh tool under a new name",
            )

    def _writable(self) -> None:
        if self.scope.is_tenant and not self.trusted:
            raise NotPermitted(
                "tenant tools are read-only here",
                hint="promotion to the tenant needs an admin decision (not available yet)",
            )

    async def _tenant(self) -> Snapshot:
        if self.scope.is_tenant:
            return Snapshot({}, 0)
        return await self.store.load(self.scope.tenant_scope())

    def _record(self, snapshot: Snapshot, name: Any) -> ToolRecord:
        validate_name(name, ())
        record = snapshot.records.get(name)
        if record is None:
            raise ToolNotFound(
                f"no tool named {name!r}", hint="see the catalog with tool(op='list')"
            )
        return record

    @staticmethod
    def _fields(raw: Mapping[str, Any], base: Optional[ToolVersion]) -> dict[str, Any]:
        def pick(key: str, fallback: Any, optional: bool = False) -> Any:
            if key in raw:
                return raw[key]
            if base is None and not optional:
                raise InvalidRequest(
                    f"{key} is required",
                    hint="create needs description, args_schema, code and tests",
                )
            return fallback

        needs = pick("needs", list(base.needs) if base else [], optional=True)
        capabilities = pick(
            "capabilities", list(base.capabilities) if base else [], optional=True
        )
        for label, value in (("needs", needs), ("capabilities", capabilities)):
            if not isinstance(value, list) or not all(
                isinstance(v, str) for v in value
            ):
                raise InvalidRequest(f"{label} must be a list of strings")
        tests_raw = pick("tests", [t.to_dict() for t in base.tests] if base else [])
        if not isinstance(tests_raw, list):
            raise InvalidRequest(
                "tests must be a list of {name, args, expect}",
                hint='e.g. [{"name":"basic","args":{"n":1},"expect":{"contains":"1"}}]',
            )
        if len(tests_raw) > MAX_TESTS_SUBMITTED:
            raise InvalidRequest(
                f"{len(tests_raw)} tests submitted; send at most {MAX_TESTS_SUBMITTED}"
            )
        args_schema = pick("args_schema", base.args_schema if base else {})
        if not isinstance(args_schema, dict):
            raise InvalidRequest(
                "args_schema must be a JSON-schema object",
                hint=(
                    "you sent a string: send the object itself, not its JSON text. "
                    if isinstance(args_schema, str)
                    else ""
                )
                + 'e.g. {"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}',
            )
        io = pick("io", base.io.to_dict() if base else {}, optional=True)
        if io is not None and not isinstance(io, dict):
            raise InvalidRequest("io must be an object {hosts, credential, operations}")
        return {
            "io": io or {},
            "description": pick("description", base.description if base else ""),
            "args_schema": args_schema,
            "code": pick("code", base.code if base else ""),
            "needs": needs,
            "capabilities": capabilities,
            "tests": tuple(ToolTest.from_raw(t) for t in tests_raw),
        }

    def _event(self, body: ToolVersionEvent) -> Event:
        return Event(self.ids.new_id(), body)

    def _vevent(
        self,
        version: ToolVersion,
        state: VersionStatus,
        reason: str = "",
        content: bool = False,
    ) -> Event:
        return self._event(
            ToolVersionEvent(
                tool=version.name,
                version=version.number,
                hash=version.hash,
                state=state.value,
                by=self.scope.user_id or "",
                base_hash=version.parent_hash,
                reason=reason,
                content=version.to_dict() if content else None,
            )
        )

    def _tested(self, version: ToolVersion, report: GateReport) -> Event:
        return self._event(
            ToolTested(
                tool=version.name,
                version=version.number,
                hash=version.hash,
                # tests all passed, only a person's approval is missing: still a pass
                passed=report.passed or report.awaiting_approval,
                report=report.to_dict(),
            )
        )

    @staticmethod
    def _rejected(version: ToolVersion, report: GateReport) -> GateRejected:
        return GateRejected(
            f"{version.name!r} v{version.number} was not accepted ({report.stage} stage)",
            details={
                "stage": report.stage,
                "violations": [v.to_dict() for v in report.violations],
                "tests": [t.to_dict() for t in report.tests],
            },
        )

    @staticmethod
    def _summary(version: ToolVersion, status: VersionStatus) -> dict[str, Any]:
        return {
            "name": version.name,
            "version": version.number,
            "hash": version.hash[:16],
            "status": status.value,
        }

    async def _append(
        self, snapshot: Snapshot, events: list[Event], *, expected: bool = True
    ) -> None:
        await self.store.append(
            self.scope,
            events,
            actor=self.recorder.actor,
            expected_catalog_version=snapshot.catalog_version if expected else None,
        )

    async def _submit(
        self,
        snapshot: Snapshot,
        record: Optional[ToolRecord],
        version: ToolVersion,
        cause: str,
        reason: str,
    ) -> dict[str, Any]:
        """Gate ``version`` and append its events atomically."""
        if record is not None:
            for entry in record.entries:
                if entry.version.hash == version.hash:
                    if entry.status is VersionStatus.ACTIVE:
                        raise InvalidRequest(
                            f"v{entry.version.number} already has exactly this content",
                            hint="change something (code, tests, schema) or leave it as is",
                        )
                    if entry.status is VersionStatus.PENDING and self.desk is not None:
                        return await self._pending_result(entry.version)
                    raise InvalidRequest(
                        f"v{entry.version.number} already has exactly this content "
                        f"(status {entry.status.value})",
                        hint=f"to return to it use tool(op='rollback', name=..., version={entry.version.number})",
                    )
        report = await self.gate.evaluate(version)
        events = [
            self._vevent(version, VersionStatus.DRAFT, cause, content=True),
            self._tested(version, report),
        ]
        if not report.passed and not report.awaiting_approval:
            events.append(
                self._vevent(version, VersionStatus.REJECTED, f"gate: {report.stage}")
            )
            await self._append(snapshot, events)
            raise self._rejected(version, report)
        if report.awaiting_approval and self.desk is not None:
            return await self._park(snapshot, record, version, events, cause)
        if report.awaiting_approval:  # no desk: a person can not be asked
            events.append(
                self._vevent(version, VersionStatus.REJECTED, "gate: approval")
            )
            await self._append(snapshot, events)
            raise self._rejected(version, report)
        events.append(self._vevent(version, VersionStatus.TESTED, "gate passed"))
        old = record.active if record else None
        if old is not None:
            events.append(
                self._vevent(
                    old, VersionStatus.DEPRECATED, f"replaced by v{version.number}"
                )
            )
        events.append(self._vevent(version, VersionStatus.ACTIVE, reason or cause))
        await self._append(snapshot, events)
        note = _active_note(version)
        if old is None and version.number > 1:
            note += (
                f". It is v{version.number} only because {version.number - 1} earlier "
                "attempt(s) were refused (every attempt takes a number); it is the "
                "first version that works, so do not update it to 'fix' the number"
            )
        return {
            "tool": self._summary(version, VersionStatus.ACTIVE),
            "tests": {"passed": len(report.tests), "total": len(report.tests)},
            "replaced": old.number if old else None,
            "note": note,
        }

    async def _park(
        self,
        snapshot: Snapshot,
        record: Optional[ToolRecord],
        version: ToolVersion,
        events: list[Event],
        cause: str,
    ) -> dict[str, Any]:
        """Tests passed, a person's approval is missing: the version waits in
        ``pending_approval`` (an edit supersedes older pending versions: an
        approval is bound to one hash and never carries over)."""
        assert self.desk is not None
        events.append(self._vevent(version, VersionStatus.PENDING, "awaiting approval"))
        superseded = []
        if record is not None:
            for entry in record.entries:
                if entry.status is VersionStatus.PENDING:
                    superseded.append(entry.version)
                    events.append(
                        self._vevent(
                            entry.version,
                            VersionStatus.REJECTED,
                            f"superseded by v{version.number}",
                        )
                    )
        await self._append(snapshot, events)
        for old in superseded:
            await self.desk.cancel(self.scope, old.name, old.hash)
        return await self._pending_result(version)

    async def _pending_result(self, version: ToolVersion) -> dict[str, Any]:
        assert self.desk is not None
        approval = await self.desk.open(self.scope, version, self.recorder.actor.run_id)
        return {
            "tool": self._summary(version, VersionStatus.PENDING),
            "tests": {"passed": len(version.tests), "total": len(version.tests)},
            "approval": {
                "id": approval.approval_id,
                "bound_to_hash": version.hash[:16],
                "hash": version.hash,
                "expires_in_ms": int(getattr(self.desk, "ttl_ms", 0) or 0),
                "needs": list(approval.roles),
                "capabilities": list(approval.capabilities),
                "hosts": list(approval.hosts),
                "credential": approval.credential,
            },
            "note": "NOT active: it waits for a person to approve exactly this "
            "version. You cannot approve it and no card can offer to. Tell the "
            "user it is waiting; it works only after approval. Any edit needs a "
            "new approval.",
        }

    # ---------- ops ----------

    async def _create(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        self._writable()
        name = validate_name(raw.get("name"), self.reserved)
        snapshot = await self.store.load(self.scope)
        record = snapshot.records.get(name)
        tenant = (await self._tenant()).records.get(name)
        if (record and record.state is ToolState.ACTIVE) or (
            tenant and tenant.state is ToolState.ACTIVE
        ):
            raise AlreadyExists(
                f"a tool named {name!r} already exists",
                hint="mutate it with op='update' (send only the fields that change), "
                "or choose another name",
            )
        active = sum(1 for r in snapshot.records.values() if r.active is not None)
        if active >= MAX_ACTIVE_TOOLS:
            raise NotPermitted(
                f"you already have {active} active tools (the limit is {MAX_ACTIVE_TOOLS})",
                hint="reuse or update an existing tool, or delete ones you no longer need",
            )
        self._room_for_version(record)
        fields = self._fields(raw, None)
        twin = self._twin(fields.get("code"), snapshot, await self._tenant())
        if twin is not None:
            raise AlreadyExists(
                f"{twin!r} already has exactly this code",
                hint=f"call {twin!r} (or change it with op='update'); a second "
                "tool for the same job is not created",
            )
        version = ToolVersion.build(
            name=name,
            number=record.next_number if record else 1,
            parent_hash=record.latest.hash if record else "",
            created_at_ms=self.clock.now_ms(),
            **fields,
        )
        return await self._submit(
            snapshot, record, version, "create", str(raw.get("reason", ""))
        )

    async def _update(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        self._writable()
        snapshot = await self.store.load(self.scope)
        name = raw.get("name")
        record = snapshot.records.get(name) if isinstance(name, str) else None
        if record is None:
            tenant = (
                (await self._tenant()).records.get(name)
                if isinstance(name, str)
                else None
            )
            if tenant is not None:
                raise NotPermitted(
                    f"{name!r} is a tenant tool and cannot be changed here",
                    hint="create your own tool with a different name",
                )
        record = self._record(snapshot, name)
        base = record.active
        if base is None:
            raise ToolNotFound(
                f"{name!r} has no active version (it is {record.state.value})",
                hint="use op='rollback' to restore a version, or op='create' to start over",
            )
        if not any(key in raw for key in FIELDS):
            raise InvalidRequest(
                "nothing to change",
                hint=f"send at least one of {list(FIELDS)} (only changed fields)",
            )
        self._room_for_version(record)
        fields = self._fields(raw, base)
        version = ToolVersion.build(
            name=base.name,
            number=record.next_number,
            parent_hash=base.hash,
            created_at_ms=self.clock.now_ms(),
            **fields,
        )
        return await self._submit(
            snapshot, record, version, "update", str(raw.get("reason", ""))
        )

    async def _delete(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        self._writable()
        snapshot = await self.store.load(self.scope)
        record = self._record(snapshot, raw.get("name"))
        active = record.active
        if active is None:
            raise ToolNotFound(f"{record.name!r} is already {record.state.value}")
        await self._append(
            snapshot,
            [
                self._vevent(
                    active, VersionStatus.DELETED, str(raw.get("reason", "deleted"))
                )
            ],
        )
        return {
            "tool": self._summary(active, VersionStatus.DELETED),
            "note": "versions are kept; restore with op='rollback'",
        }

    async def _rollback(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        self._writable()
        snapshot = await self.store.load(self.scope)
        record = self._record(snapshot, raw.get("name"))
        target = raw.get("version") or record.previous_activation()
        if target is None:
            raise InvalidRequest(
                f"{record.name!r} has no earlier version to return to",
                hint="see op='read' for its history",
            )
        entry = record.entry(target)
        if entry.status is VersionStatus.ACTIVE:
            raise InvalidRequest(f"v{target} is already active")
        if entry.status not in ROLLBACK_TARGETS:
            raise InvalidRequest(
                f"v{target} is {entry.status.value} and never passed the gate",
                hint="choose a tested, deprecated or deleted version (op='read' lists them)",
            )
        report = await self.gate.evaluate(entry.version)  # gated again: fail closed
        events = [self._tested(entry.version, report)]
        if not report.passed:
            await self._append(snapshot, events)
            raise self._rejected(entry.version, report)
        old = record.active
        if old is not None:
            events.append(
                self._vevent(old, VersionStatus.DEPRECATED, f"rolled back to v{target}")
            )
        events.append(
            self._vevent(
                entry.version, VersionStatus.ACTIVE, str(raw.get("reason", "rollback"))
            )
        )
        await self._append(snapshot, events)
        return {
            "tool": self._summary(entry.version, VersionStatus.ACTIVE),
            "replaced": old.number if old else None,
        }

    async def _test(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        snapshot = await self.store.load(self.scope)
        record = self._record(snapshot, raw.get("name"))
        number = raw.get("version")
        version = (
            record.entry(number).version if number else (record.active or record.latest)
        )
        report = await self.gate.evaluate(version)
        await self.recorder.record(self._tested(version, report).body)
        return {
            "tool": {
                "name": version.name,
                "version": version.number,
                "hash": version.hash[:16],
            },
            "passed": report.passed,
            "stage": report.stage,
            "violations": [v.to_dict() for v in report.violations],
            "tests": [t.to_dict() for t in report.tests],
        }

    async def _read(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        snapshot = await self.store.load(self.scope)
        name = raw.get("name")
        scope_label = "user"
        if isinstance(name, str) and name not in snapshot.records:
            tenant = await self._tenant()
            if name in tenant.records:
                snapshot, scope_label = tenant, "tenant"
        record = self._record(snapshot, name)
        number = raw.get("version")
        entry = record.entry(number) if number else None
        version = entry.version if entry else (record.active or record.latest)
        status = (
            entry.status
            if entry
            else next(
                e.status for e in record.entries if e.version.number == version.number
            )
        )
        return {
            "tool": {
                **self._summary(version, status),
                "scope": scope_label,
                "state": record.state.value,
                "description": version.description,
                "args_schema": version.args_schema,
                "needs": list(version.needs),
                "capabilities": list(version.capabilities),
                "code": version.code,
                "tests": [t.to_dict() for t in version.tests],
                **({"io": version.io.to_dict()} if not version.io.empty else {}),
            },
            "history": [
                {
                    "version": e.version.number,
                    "hash": e.version.hash[:16],
                    "status": e.status.value,
                    "reason": e.reason,
                    "created_at_ms": e.version.created_at_ms,
                }
                for e in record.entries
            ],
        }

    async def peek(
        self, name: Any, *, latest: bool = False
    ) -> Optional[dict[str, Any]]:
        """A tool's headline facts for the event stream (None when unknown).

        ``latest``: the newest version whatever its status (a rejected attempt);
        otherwise the active version, else the newest. Never raises.
        """
        if not isinstance(name, str):
            return None
        try:
            snapshot = await self.store.load(self.scope)
            record = snapshot.records.get(name)
            if record is None:
                record = (await self._tenant()).records.get(name)
            if record is None:
                return None
            entry = record.entries[-1]
            if not latest:
                entry = next(
                    (e for e in record.entries if e.status is VersionStatus.ACTIVE),
                    entry,
                )
            version = entry.version
            return {
                "name": name,
                "version": version.number,
                "status": entry.status.value,
                "description": version.summary,
                "capabilities": list(version.capabilities),
            }
        except Exception:
            return None

    async def _list(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        query = str(raw.get("query", "")).lower()
        include_deleted = bool(raw.get("include_deleted", False))
        user = await self.store.load(self.scope)
        tenant = await self._tenant()
        rows: dict[str, dict[str, Any]] = {}
        for label, snapshot in (
            ("tenant", tenant),
            ("user", user),
        ):  # user shadows tenant
            for name, record in snapshot.records.items():
                if record.state is ToolState.DELETED and not include_deleted:
                    if label == "user":
                        rows.pop(name, None)  # a deleted own tool hides the tenant's
                    continue
                shown = record.active or record.latest
                rows[name] = {
                    "name": name,
                    "summary": shown.summary,
                    "version": shown.number,
                    "state": record.state.value,
                    "scope": label,
                    "capabilities": list(shown.capabilities),
                    "needs": list(shown.needs),
                }
        tools = sorted(rows.values(), key=lambda r: r["name"])
        if query:
            tools = [
                t for t in tools if query in t["name"] or query in t["summary"].lower()
            ]
        return {"tools": tools, "count": len(tools)}


def _active_note(version: ToolVersion) -> str:
    """What the model is told when a version went live. A tool that shows UI
    shows nothing until it is called (its declared tests commit nothing), so the
    note says so; the call itself is the next step (the tool is bound then)."""
    note = f"active now; call it by name ({version.name}) in your next step"
    if any(c.value.startswith("ui.") for c in version.capability_set):
        note += (
            ": creating a UI tool shows nothing to the user, calling it with the "
            "real data does"
        )
    return note


def forge_actor(run_id: Optional[str]) -> Actor:
    return Actor("adaptive", run_id)


__all__ = [
    "ALLOWED_KEYS",
    "FIELDS",
    "Forge",
    "OPS",
    "READ_OPS",
    "WRITE_OPS",
    "forge_actor",
]
