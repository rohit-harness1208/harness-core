"""Shared pieces of the feature access admin services: constants, the
``Actor``, serializers, cursor codec and :class:`FeatureAccessServiceBase`
(repository wiring, tenant lookup, audit writer, group-reference check).

Every write runs in ONE transaction (``repo.transaction()``) that also writes
exactly one audit row. Optimistic concurrency: writers send back the
``updated_at`` they loaded; the row is locked (FOR UPDATE) and compared, and a
mismatch is ``409 stale_update`` carrying ``current_updated_at``. A write that
changes nothing does not bump ``updated_at`` and writes no audit row.

Copied from ``feature_access/services/common.py``.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from control_plane.auth.domain.feature_access.errors import FeatureAccessError
from control_plane.auth.domain.feature_access.evaluator import (
    GroupDef,
    UserContext,
)
from control_plane.auth.domain.feature_access.rules import (
    RuleValidationError,
    validate_rule,
)

FEATURE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{2,63}$")
IDENTIFIED_BY = ("email", "user_id")
MAX_GROUP_MEMBERS = 10_000
MAX_MEMBERS_PER_CALL = 5_000
MAX_NAME_LENGTH = 255


@dataclass(frozen=True)
class Actor:
    email: str
    sub: str
    role: str
    ip: Optional[str] = None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt is not None else None


def same_instant(a: datetime, b: datetime) -> bool:
    if a.tzinfo is None:
        a = a.replace(tzinfo=timezone.utc)
    if b.tzinfo is None:
        b = b.replace(tzinfo=timezone.utc)
    return a == b


def not_found(kind: str, ident: str) -> FeatureAccessError:
    return FeatureAccessError(404, f"{kind}_not_found", f"No {kind} {ident}.")


def stale(kind: str, current: datetime) -> FeatureAccessError:
    return FeatureAccessError(
        409,
        "stale_update",
        f"Someone changed this {kind} after you loaded it. Reload and try again.",
        current_updated_at=iso(current),
    )


def clean_name(name: Any, field: str = "name") -> str:
    if not isinstance(name, str) or not name.strip():
        raise FeatureAccessError(400, "invalid_request", f"{field} is required.")
    name = name.strip()
    if len(name) > MAX_NAME_LENGTH:
        raise FeatureAccessError(
            400, "invalid_request", f"{field} is at most {MAX_NAME_LENGTH} chars."
        )
    return name


def valid_rule(rule: Any) -> dict:
    try:
        return validate_rule(rule)
    except RuleValidationError as e:
        raise FeatureAccessError(400, "invalid_rule", str(e), path=e.path)


def parse_group_ids(values: Sequence[Any]) -> list[uuid.UUID]:
    out: list[uuid.UUID] = []
    bad = []
    for v in values or []:
        try:
            gid = uuid.UUID(str(v))
        except ValueError:
            bad.append(str(v))
            continue
        if gid not in out:
            out.append(gid)
    if bad:
        raise FeatureAccessError(
            400, "invalid_group_ids", "Unknown group ids.", group_ids=bad
        )
    return out


def group_def(row: Any) -> GroupDef:
    return GroupDef(
        id=row.id,
        name=row.name,
        identified_by=row.identified_by,
        members=frozenset(row.identifier_value or ()),
    )


def feature_out(row: Any) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "tenant_id": row.tenant_id,
        "feature_key": row.feature_key,
        "name": row.name,
        "description": row.description,
        "is_enabled": bool(row.is_enabled),
        "group_ids": [str(g) for g in row.group_ids or ()],
        "rule": row.rule,
        "created_by": row.created_by,
        "created_at": iso(row.created_at),
        "updated_by": row.updated_by,
        "updated_at": iso(row.updated_at),
    }


def group_out(row: Any) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "tenant_id": row.tenant_id,
        "name": row.name,
        "identified_by": row.identified_by,
        "member_count": len(row.identifier_value or ()),
        "created_by": row.created_by,
        "created_at": iso(row.created_at),
        "updated_by": row.updated_by,
        "updated_at": iso(row.updated_at),
    }


def feature_snapshot(row: Any) -> dict[str, Any]:
    return {
        "feature_key": row.feature_key,
        "name": row.name,
        "description": row.description,
        "is_enabled": bool(row.is_enabled),
        "group_ids": [str(g) for g in row.group_ids or ()],
        "rule": row.rule,
    }


def user_out(u: UserContext) -> dict[str, Any]:
    return {
        "user_id": u.user_id,
        "email": u.email,
        "name": u.name,
        "role": u.role,
        "persona": u.persona,
        "sub_ta": list(u.sub_ta),
    }


def encode_cursor(created_at: datetime, row_id: uuid.UUID) -> str:
    raw = json.dumps({"c": created_at.isoformat(), "i": str(row_id)})
    return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def decode_cursor(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode()).decode())
        return datetime.fromisoformat(data["c"]), uuid.UUID(data["i"])
    except (ValueError, KeyError, TypeError, binascii.Error):
        raise FeatureAccessError(400, "invalid_cursor", "cursor is not valid.")


class FeatureAccessServiceBase:
    """Repository wiring + helpers shared by the per-resource services."""

    def __init__(self, repo: Optional[Any] = None):
        if repo is None:
            from control_plane.auth.repositories.feature_access import (
                FeatureAccessRepository,
            )

            repo = FeatureAccessRepository()
        self.repo = repo

    # ------------------------------------------------------------------ helpers

    async def _tenant_uuid(self, s, tenant: str) -> uuid.UUID:
        tid = await self.repo.tenant_uuid(s, tenant)
        if tid is None:
            # The audit table FKs tenants.id; without it no write can be audited.
            raise FeatureAccessError(
                400, "tenant_not_found", f"Tenant {tenant} is not registered."
            )
        return tid

    async def _audit(
        self,
        s,
        tenant_uuid: uuid.UUID,
        actor: Actor,
        *,
        entity_type: str,
        action: str,
        entity_id: uuid.UUID,
        entity_label: str,
        summary: str,
        before: Optional[dict] = None,
        after: Optional[dict] = None,
        feature_key: Optional[str] = None,
    ) -> None:
        details: dict[str, Any] = {
            "entity_id": str(entity_id),
            "entity_label": entity_label,
            "summary": summary,
            "before": before,
            "after": after,
        }
        if feature_key is not None:
            details["feature_key"] = feature_key
        await self.repo.add_audit(
            s,
            tenant_uuid=tenant_uuid,
            entity_type=entity_type,
            action=action,
            actor_sub=actor.sub,
            actor_email=actor.email,
            actor_role=actor.role,
            actor_ip=actor.ip,
            details=details,
        )

    async def _active_groups_for(
        self, s, tenant: str, group_ids: Sequence[uuid.UUID], *, lock: bool = False
    ) -> list[Any]:
        """The referenced groups; 400 if any is missing, deleted or belongs to
        another tenant (the app-level check standing in for an FK)."""
        rows = await self.repo.groups_by_ids(s, tenant, group_ids, lock_shared=lock)
        found = {r.id for r in rows}
        missing = [str(g) for g in group_ids if g not in found]
        if missing:
            raise FeatureAccessError(
                400,
                "invalid_group_ids",
                "These groups don't exist in this tenant.",
                group_ids=missing,
            )
        return rows

    async def _evaluation_inputs(self, s, tenant: str, features: Sequence[Any]):
        group_ids = sorted({g for f in features for g in (f.group_ids or ())}, key=str)
        groups = await self.repo.groups_by_ids(s, tenant, group_ids)
        need_users = any(f.is_enabled for f in features)
        users = await self.repo.list_tenant_users(s, tenant) if need_users else []
        return {g.id: group_def(g) for g in groups}, groups, users
