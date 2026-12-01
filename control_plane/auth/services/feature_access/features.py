"""Features: CRUD, list with user counts, "who gets it".

Copied from ``feature_access/services/feature_service.py``. A unique-key race is the
repository's ``DuplicateRow`` (was ``sqlalchemy``'s ``IntegrityError``); new
rows are built by tenancy's repository (``new_feature``).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from control_plane.auth.domain.feature_access.errors import (
    DuplicateRow,
    FeatureAccessError,
)
from control_plane.auth.domain.feature_access.evaluator import (
    users_with_feature,
)
from control_plane.auth.services.feature_access.access import feature_def
from control_plane.auth.services.feature_access.common import (
    FEATURE_KEY_RE,
    Actor,
    FeatureAccessServiceBase,
    clean_name,
    feature_out,
    feature_snapshot,
    iso,
    not_found,
    parse_group_ids,
    same_instant,
    stale,
    utc_now,
    valid_rule,
)


class FeatureService(FeatureAccessServiceBase):
    async def list_features(
        self,
        tenant: str,
        *,
        search: Optional[str],
        is_enabled: Optional[bool],
        page: int,
        page_size: int,
    ) -> tuple[list[dict], int]:
        async with self.repo.transaction() as s:
            rows, total = await self.repo.page_features(
                s,
                tenant,
                search=(search or "").strip() or None,
                is_enabled=is_enabled,
                offset=(page - 1) * page_size,
                limit=page_size,
            )
            group_map, _groups, users = await self._evaluation_inputs(s, tenant, rows)
        items = []
        for row in rows:
            fd = feature_def(row)
            items.append(
                {
                    "id": str(row.id),
                    "feature_key": row.feature_key,
                    "name": row.name,
                    "is_enabled": bool(row.is_enabled),
                    "group_count": sum(1 for g in fd.group_ids if g in group_map),
                    "condition_count": len((row.rule or {}).get("conditions") or []),
                    "user_count": len(users_with_feature(users, fd, group_map)),
                    "updated_by": row.updated_by,
                    "updated_at": iso(row.updated_at),
                }
            )
        return items, total

    async def get_feature(self, tenant: str, feature_key: str) -> dict:
        async with self.repo.transaction() as s:
            row = await self.repo.get_feature(s, tenant, feature_key)
            if row is None:
                raise not_found("feature", feature_key)
            group_map, groups, users = await self._evaluation_inputs(s, tenant, [row])
        out = feature_out(row)
        by_id = {g.id: g for g in groups}
        out["groups"] = [
            {
                "id": str(gid),
                "name": by_id[gid].name,
                "member_count": len(by_id[gid].identifier_value or ()),
            }
            for gid in row.group_ids or ()
            if gid in by_id
        ]
        out["user_count"] = len(users_with_feature(users, feature_def(row), group_map))
        return out

    async def create_feature(self, tenant: str, actor: Actor, body: dict) -> dict:

        key = body.get("feature_key")
        if not isinstance(key, str) or not FEATURE_KEY_RE.match(key):
            raise FeatureAccessError(
                400,
                "invalid_feature_key",
                "feature_key must match ^[a-z][a-z0-9_]{2,63}$.",
            )
        name = clean_name(body.get("name"))
        rule = valid_rule(body.get("rule"))
        group_ids = parse_group_ids(body.get("group_ids") or [])
        exists = FeatureAccessError(
            409, "feature_key_exists", f"{key} already exists in {tenant}."
        )
        try:
            async with self.repo.transaction() as s:
                tenant_uuid = await self._tenant_uuid(s, tenant)
                if await self.repo.get_feature(s, tenant, key) is not None:
                    raise exists
                await self._active_groups_for(s, tenant, group_ids, lock=True)
                now = utc_now()
                row = self.repo.new_feature(
                    id=uuid.uuid4(),
                    tenant_id=tenant,
                    feature_key=key,
                    name=name,
                    description=body.get("description"),
                    is_enabled=bool(body.get("is_enabled", False)),
                    group_ids=group_ids,
                    rule=rule,
                    created_by=actor.email,
                    created_at=now,
                    updated_by=actor.email,
                    updated_at=now,
                )
                await self.repo.add(s, row)
                await self._audit(
                    s,
                    tenant_uuid,
                    actor,
                    entity_type="feature",
                    action="create",
                    entity_id=row.id,
                    entity_label=name,
                    feature_key=key,
                    summary=f"Created {name}",
                    after=feature_snapshot(row),
                )
        except DuplicateRow:
            # Lost a race with a concurrent create of the same key.
            raise exists
        return feature_out(row)

    async def update_feature(
        self,
        tenant: str,
        actor: Actor,
        feature_key: str,
        changes: dict,
        expected_updated_at: datetime,
    ) -> dict:
        clean: dict[str, Any] = {}
        if "name" in changes:
            clean["name"] = clean_name(changes["name"])
        if "description" in changes:
            clean["description"] = changes["description"]
        if "is_enabled" in changes:
            if not isinstance(changes["is_enabled"], bool):
                raise FeatureAccessError(
                    400, "invalid_request", "is_enabled must be true or false."
                )
            clean["is_enabled"] = changes["is_enabled"]
        if "rule" in changes:
            clean["rule"] = valid_rule(changes["rule"])
        if "group_ids" in changes:
            clean["group_ids"] = parse_group_ids(changes["group_ids"] or [])

        async with self.repo.transaction() as s:
            row = await self.repo.get_feature(s, tenant, feature_key, lock=True)
            if row is None:
                raise not_found("feature", feature_key)
            if not same_instant(row.updated_at, expected_updated_at):
                raise stale("feature", row.updated_at)

            before_all = feature_snapshot(row)
            current = dict(before_all)
            current["group_ids"] = list(row.group_ids or ())
            changed = [k for k, v in clean.items() if current.get(k) != v]
            if not changed:
                return feature_out(row)
            if "group_ids" in changed:
                await self._active_groups_for(s, tenant, clean["group_ids"], lock=True)
            tenant_uuid = await self._tenant_uuid(s, tenant)

            for k in changed:
                setattr(row, k, clean[k])
            row.updated_by = actor.email
            row.updated_at = utc_now()
            await s.flush()
            after_all = feature_snapshot(row)

            if changed == ["is_enabled"]:
                summary = "Switched on" if row.is_enabled else "Switched off"
            else:
                summary = "Changed " + ", ".join(changed)
            await self._audit(
                s,
                tenant_uuid,
                actor,
                entity_type="feature",
                action="update",
                entity_id=row.id,
                entity_label=row.name,
                feature_key=row.feature_key,
                summary=summary,
                before={k: before_all[k] for k in changed},
                after={k: after_all[k] for k in changed},
            )
        return feature_out(row)

    async def delete_feature(
        self,
        tenant: str,
        actor: Actor,
        feature_key: str,
        expected_updated_at: datetime,
    ) -> None:
        async with self.repo.transaction() as s:
            row = await self.repo.get_feature(s, tenant, feature_key, lock=True)
            if row is None:
                raise not_found("feature", feature_key)
            if not same_instant(row.updated_at, expected_updated_at):
                raise stale("feature", row.updated_at)
            tenant_uuid = await self._tenant_uuid(s, tenant)
            now = utc_now()
            row.deleted_at = now
            row.deleted_by = actor.email
            row.updated_at = now
            row.updated_by = actor.email
            await s.flush()
            await self._audit(
                s,
                tenant_uuid,
                actor,
                entity_type="feature",
                action="delete",
                entity_id=row.id,
                entity_label=row.name,
                feature_key=row.feature_key,
                summary=f"Deleted {row.name}",
                before=feature_snapshot(row),
            )

    async def feature_users(
        self, tenant: str, feature_key: str, *, page: int, page_size: int
    ) -> tuple[dict, list[dict], int]:
        async with self.repo.transaction() as s:
            row = await self.repo.get_feature(s, tenant, feature_key)
            if row is None:
                raise not_found("feature", feature_key)
            group_map, _groups, users = await self._evaluation_inputs(s, tenant, [row])
        winners = users_with_feature(users, feature_def(row), group_map)
        winners.sort(key=lambda pair: (pair[0].email, pair[0].user_id))
        start = (page - 1) * page_size
        items = [
            {"user_id": u.user_id, "email": u.email, "name": u.name, "via": d.via}
            for u, d in winners[start : start + page_size]
        ]
        meta = {"feature_key": row.feature_key, "is_enabled": bool(row.is_enabled)}
        return meta, items, len(winners)
