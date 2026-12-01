"""What an approver is shown, as plain data (pure: stdlib and the domain only).

``build_review`` turns an approval record and the stored tool version it is
bound to into one JSON-ready payload that any frontend can render: identity of
the request (tool, version, short hash, author), what the version may do
(capabilities, declared hosts, the credential NAME, each declared operation with
its write and read-back flags), what changed against the version it would
replace (a unified diff of the code computed here, plus the structural changes
to capabilities, hosts and credential), who has approved and who is still
needed, and the expiry. Nothing here reads the agent's own words (the
description is returned, marked as the agent's text) and a credential value
never enters: the domain only holds its name.

Time comes in as numbers from the SERVER's clocks: ``now_monotonic_ms`` decides
expiry (as the approval record does) and ``now_wall_ms`` only turns the
remaining time into a display timestamp, so a client clock is never trusted.
"""

from __future__ import annotations

import difflib
from typing import Any, Optional, Sequence

from control_plane.agent.adaptive.domain.approvals import (
    ApprovalRecord,
    ApprovalState,
    same_person,
)
from control_plane.agent.adaptive.domain.tool import (
    ToolRecord,
    ToolVersion,
    VersionStatus,
)

SHORT_HASH = 12
#: a diff longer than this many lines is cut (the full code is in ``code``)
MAX_DIFF_LINES = 400
#: statuses of a version that really served (a rejected attempt never did)
_SERVED = (VersionStatus.ACTIVE, VersionStatus.DEPRECATED, VersionStatus.DELETED)


def base_version(tool: ToolRecord, number: int) -> Optional[ToolVersion]:
    """The version ``number`` would replace: the active one, else the one that
    served last before it. ``None`` for a tool that never served (first
    version): there is nothing to diff against."""
    active = tool.active
    if active is not None and active.number != number:
        return active
    for entry in reversed(tool.entries):
        if entry.version.number < number and entry.status in _SERVED:
            return entry.version
    return None


def code_diff(old: str, new: str, old_label: str, new_label: str) -> dict[str, Any]:
    lines = list(
        difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            fromfile=old_label,
            tofile=new_label,
            lineterm="",
            n=3,
        )
    )
    added = sum(1 for x in lines if x.startswith("+") and not x.startswith("+++"))
    removed = sum(1 for x in lines if x.startswith("-") and not x.startswith("---"))
    return {
        "unified": "\n".join(lines[:MAX_DIFF_LINES]),
        "added": added,
        "removed": removed,
        "truncated": len(lines) > MAX_DIFF_LINES,
        "unchanged": not lines,
    }


def _delta(old: Sequence[str], new: Sequence[str]) -> dict[str, list[str]]:
    return {
        "added": sorted(set(new) - set(old)),
        "removed": sorted(set(old) - set(new)),
    }


def _operations(version: ToolVersion) -> list[dict[str, Any]]:
    out = []
    for op in version.io.operations:
        out.append(
            {
                "name": op.name,
                "method": op.method,
                "path": op.path,
                "write": bool(op.write or op.method.upper() not in ("GET", "HEAD")),
                "readback": op.readback.to_dict() if op.readback else None,
            }
        )
    return out


def _approvers(
    record: ApprovalRecord, viewer: Sequence[str], expired: bool
) -> dict[str, Any]:
    done = dict(record.approvals)
    steps = []
    for role in record.roles:
        by = done.get(role)
        steps.append(
            {"role": role, "status": "approved" if by else "waiting", "by": by}
        )
    waiting = [s["role"] for s in steps if s["status"] == "waiting"]
    mine = [v for v in viewer if v]
    blocked = ""
    if not record.pending:
        blocked = f"already {record.state.value}"
    elif expired:
        blocked = "expired: the agent must ask for a new approval"
    elif record.author and any(same_person(v, record.author) for v in mine):
        blocked = "the author of a tool cannot approve it"
    elif any(same_person(v, by) for v in mine for _, by in record.approvals):
        blocked = "you already approved; a different person is needed"
    return {
        "steps": steps,
        "needs_second_approver": len(record.roles) > 1,
        "waiting_for": waiting if record.pending else [],
        "next_role": waiting[0] if waiting and record.pending else None,
        "viewer_may_decide": record.pending and not blocked,
        "viewer_blocked_reason": blocked,
    }


def build_review(
    record: ApprovalRecord,
    tool: Optional[ToolRecord],
    *,
    now_monotonic_ms: int,
    now_wall_ms: int,
    viewer: Sequence[str] = (),
) -> dict[str, Any]:
    """The review payload. ``tool`` is the stored record of the approval's tool
    (``None`` or a different hash: the version was superseded or removed, and
    the payload says so instead of showing code the approval is not bound to)."""
    remaining = record.expires_at_ms - now_monotonic_ms
    expired = record.state is ApprovalState.EXPIRED or (
        record.pending and remaining < 0
    )
    payload: dict[str, Any] = {
        "approval_id": record.approval_id,
        "tool": record.tool,
        "version": record.version,
        "hash": record.hash,
        "short_hash": record.hash[:SHORT_HASH],
        "author": record.author,
        "state": "expired" if expired else record.state.value,
        "created_ms": record.created_ms,
        "expiry": {
            "remaining_seconds": max(0, remaining // 1000),
            "expires_at_ms": now_wall_ms + remaining,
            "expired": expired,
            "clock": "server",
        },
        "approvers": _approvers(record, viewer, expired),
        "capabilities": sorted(record.capabilities),
        "hosts": sorted(record.hosts),
        "credential": record.credential,
        "version_status": "missing",
        "description": "",
        "operations": [],
        "writes": False,
        "tests": 0,
        "code": None,
        "diff": None,
        "diff_base": None,
        "changes": None,
    }
    entry = None
    if tool is not None and 1 <= record.version <= len(tool.entries):
        entry = tool.entry(record.version)
    if entry is None or entry.version.hash != record.hash:
        payload["version_status"] = "superseded" if entry else "missing"
        return payload
    version = entry.version
    ops = _operations(version)
    payload.update(
        version_status=entry.status.value,
        description=version.description,
        description_is="the agent's own text, not verified",
        operations=ops,
        writes=any(o["write"] for o in ops),
        tests=len(version.tests),
        fixtures=len(version.io.fixtures),
        code=version.code,
        code_lines=len(version.code.splitlines()),
    )
    base = base_version(tool, version.number)
    if base is None:
        return payload
    payload["diff_base"] = {
        "version": base.number,
        "short_hash": base.hash[:SHORT_HASH],
    }
    payload["diff"] = code_diff(
        base.code, version.code, f"v{base.number}", f"v{version.number}"
    )
    payload["changes"] = {
        "capabilities": _delta(base.capabilities, version.capabilities),
        "hosts": _delta(base.io.hosts, version.io.hosts),
        "credential": (
            None
            if base.io.credential == version.io.credential
            else {"from": base.io.credential, "to": version.io.credential}
        ),
        "operations": _delta(
            [f"{o.method} {o.path}" for o in base.io.operations],
            [f"{o.method} {o.path}" for o in version.io.operations],
        ),
        "description_changed": base.description != version.description,
    }
    return payload


__all__ = ["MAX_DIFF_LINES", "SHORT_HASH", "base_version", "build_review", "code_diff"]
