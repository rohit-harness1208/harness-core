"""Which version of a tool may be shown to the model (pure).

Policy (``RegistryConfig.enable_policy``):

- ``off``: governance changes nothing; the active version is exposed.
- ``non_interactive``: a version written by the scope's own user through the
  agent is exposed (today's behaviour); anything else (imported, discovered,
  written by a job) stays disabled until a person enables its exact hash.
- ``all``: nothing is exposed until a person enabled it.

A *pin* is the hash a person enabled or approved. While the active version's
model-visible part (description, argument schema, needs, capabilities) equals
the pin's, the active version follows the pin automatically (a code-only fix
does not need a new approval, but it still passed the gate). When the visible
part differs the pin is served instead (the previous approved version) and the
change is a pending diff until an owner approves it. A rejected hash is never
served.
"""

from __future__ import annotations

import dataclasses
import difflib
import hashlib
import json
from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.tool import ToolRecord, ToolVersion
from control_plane.agent.adaptive.registry.domain.fold import Key, RegistryFold

POLICIES = ("off", "non_interactive", "all")


def visible_digest(version: ToolVersion) -> str:
    """Hash of what the model (and an approver) sees of a version."""
    body = {
        "description": version.description,
        "args_schema": version.args_schema,
        "needs": list(version.needs),
        "capabilities": list(version.capabilities),
    }
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def visible_diff(old: Optional[ToolVersion], new: ToolVersion) -> dict[str, Any]:
    """The model-visible change from ``old`` to ``new``, for an approver."""
    lines: dict[str, Any] = {}
    if old is None:
        return {"new": True, "description": new.description}
    if old.description != new.description:
        lines["description"] = "\n".join(
            difflib.unified_diff(
                old.description.splitlines(),
                new.description.splitlines(),
                "approved",
                "proposed",
                lineterm="",
            )
        )
    if old.args_schema_json != new.args_schema_json:
        lines["args_schema"] = "\n".join(
            difflib.unified_diff(
                json.dumps(old.args_schema, indent=1, sort_keys=True).splitlines(),
                json.dumps(new.args_schema, indent=1, sort_keys=True).splitlines(),
                "approved",
                "proposed",
                lineterm="",
            )
        )
    for field in ("needs", "capabilities"):
        before, after = list(getattr(old, field)), list(getattr(new, field))
        if before != after:
            lines[field] = {
                "added": sorted(set(after) - set(before)),
                "removed": sorted(set(before) - set(after)),
            }
    return lines


@dataclasses.dataclass(frozen=True)
class Exposure:
    """What to bind for one tool name, and why."""

    version: Optional[ToolVersion]
    #: exposed | pending_enable | pending_diff | rejected | archived
    status: str
    #: the version awaiting a decision (a pending diff or an unenabled tool)
    pending: Optional[ToolVersion] = None


def _origin_is_agent(version_by: str, scope_user: Optional[str]) -> bool:
    return bool(scope_user) and version_by == scope_user


def exposure(
    record: ToolRecord,
    fold: RegistryFold,
    *,
    policy: str,
    scope_user: Optional[str],
) -> Exposure:
    """The exposure of ``record`` (its active version), or why none."""
    key: Key = ("tool", record.name)
    active = record.active
    if active is None:
        return Exposure(None, "inactive")
    if key in fold.archived:
        return Exposure(None, "archived")
    if active.hash in fold.rejected.get(key, set()):
        pinned = _pinned_version(record, fold, key)
        return Exposure(pinned, "rejected" if pinned is None else "exposed")
    if policy == "off":
        return Exposure(active, "exposed")
    pin = _pinned_version(record, fold, key)
    if pin is None:
        if policy == "non_interactive" and _origin_is_agent(
            fold.author_of.get(active.hash, ""), scope_user
        ):
            return Exposure(active, "exposed")
        return Exposure(None, "pending_enable", active)
    if pin.hash == active.hash or visible_digest(pin) == visible_digest(active):
        return Exposure(active, "exposed")
    return Exposure(pin, "pending_diff", active)


def _pinned_version(
    record: ToolRecord, fold: RegistryFold, key: Key
) -> Optional[ToolVersion]:
    pinned = fold.pinned.get(key)
    if not pinned:
        return None
    for entry in record.entries:
        if entry.version.hash == pinned:
            return entry.version
    return None


def pending_diffs(
    records: Mapping[str, ToolRecord],
    fold: RegistryFold,
    *,
    policy: str,
    scope_user: Optional[str],
) -> list[dict[str, Any]]:
    """Everything waiting for a person: new tools to enable and changed
    descriptions to approve, each with the diff an approver needs."""
    out = []
    for name, record in sorted(records.items()):
        ex = exposure(record, fold, policy=policy, scope_user=scope_user)
        if ex.status not in ("pending_enable", "pending_diff") or ex.pending is None:
            continue
        key = ("tool", name)
        meta = fold.meta.get(key)
        out.append(
            {
                "name": name,
                "status": ex.status,
                "hash": ex.pending.hash,
                "version": ex.pending.number,
                "owner": meta.owner
                if meta
                else fold.author_of.get(ex.pending.hash, ""),
                "diff": visible_diff(ex.version, ex.pending),
            }
        )
    return out


__all__ = [
    "Exposure",
    "POLICIES",
    "exposure",
    "pending_diffs",
    "visible_diff",
    "visible_digest",
]
