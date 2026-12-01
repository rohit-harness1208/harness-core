"""User groups: CRUD, paged members, add/remove buckets, in-use guard.

Copied from ``feature_access/services/group_service.py``. A unique-name race is the
repository's ``DuplicateRow`` (was ``sqlalchemy``'s ``IntegrityError``); new
rows are built by tenancy's repository (``new_group``).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional, Sequence

from control_plane.auth.domain.feature_access.errors import (
    DuplicateRow,
    FeatureAccessError,
)
from control_plane.auth.domain.feature_access.rules import (
    is_valid_email,
    is_valid_user_id,
    normalize_value,
)
from control_plane.auth.services.feature_access.common import (
    IDENTIFIED_BY,
    MAX_GROUP_MEMBERS,
    MAX_MEMBERS_PER_CALL,
    Actor,
    FeatureAccessServiceBase,
    clean_name,
    group_out,
    iso,
    not_found,
    same_instant,
    stale,
    utc_now,
)


class GroupService(FeatureAccessServiceBase):
    async def list_groups(
        self, tenant: str, *, page: int, page_size: int
    ) -> tuple[list[dict], int]:
        async with self.repo.transaction() as s:
            rows, total = await self.repo.page_groups(
                s, tenant, offset=(page - 1) * page_size, limit=page_size
            )
            users_of = await self.repo.features_using_groups(
                s, tenant, [r.id for r in rows]
            )
        items = []
        for row in rows:
            items.append(
                {
                    "id": str(row.id),
                    "name": row.name,
                    "identified_by": row.identified_by,
                    "member_count": len(row.identifier_value or ()),
                    "used_by": [
                        {"feature_key": f.feature_key, "name": f.name}
                        for f in users_of
                        if row.id in (f.group_ids or ())
                    ],
                    "updated_at": iso(row.updated_at),
                }
            )
        return items, total

    async def get_group(
        self,
        tenant: str,
        group_id: uuid.UUID,
        *,
        search: Optional[str],
        page: int,
        page_size: int,
    ) -> tuple[dict, list[dict], int]:
        search = (search or "").strip().lower()
        async with self.repo.transaction() as s:
            row = await self.repo.get_group(s, tenant, group_id)
            if row is None:
                raise not_found("group", str(group_id))
            members = sorted(row.identifier_value or ())
            start = (page - 1) * page_size
            # Without a search only the requested page is resolved to users;
            # a search also matches on name, so it resolves every member.
            to_resolve = members if search else members[start : start + page_size]
            resolvable = [
                v
                for v in to_resolve
                if row.identified_by == "email" or is_valid_user_id(v)
            ]
            found = await self.repo.users_by_identity(
                s, tenant, row.identified_by, resolvable
            )
            used_by = await self.repo.features_using_groups(s, tenant, [row.id])

        by_ident = {u.identity(row.identified_by): u for u in found}

        def member(value: str) -> dict:
            u = by_ident.get(value)
            return {
                "value": value,
                "user_id": u.user_id if u else None,
                "name": u.name if u else None,
                "persona": u.persona if u else None,
                "sub_ta": list(u.sub_ta) if u else [],
                "found": u is not None,
            }

        if search:
            rows_out = [
                m
                for m in map(member, members)
                if search in m["value"] or search in (m["name"] or "").lower()
            ]
            total = len(rows_out)
            rows_out = rows_out[start : start + page_size]
        else:
            rows_out = [member(v) for v in to_resolve]
            total = len(members)

        out = group_out(row)
        out["used_by"] = [
            {"feature_key": f.feature_key, "name": f.name} for f in used_by
        ]
        return out, rows_out, total

    async def _classify(
        self,
        s,
        tenant: str,
        identified_by: str,
        current: list[str],
        add: Sequence[Any],
        remove: Sequence[Any],
    ) -> tuple[list[str], dict[str, list[str]]]:
        """Apply ``remove`` then ``add`` to ``current``; return the new member
        list and the ``members_result`` buckets.

        A value is ``invalid`` if it isn't an email / users.id UUID, and
        ``not_found`` if it is well-formed but matches no active user of this
        tenant — neither is added. Removes run first, so a value in both
        lists ends up in the group.
        """
        if len(add) > MAX_MEMBERS_PER_CALL or len(remove) > MAX_MEMBERS_PER_CALL:
            raise FeatureAccessError(
                400,
                "too_many_members",
                f"At most {MAX_MEMBERS_PER_CALL} values per add/remove.",
            )
        valid = is_valid_email if identified_by == "email" else is_valid_user_id
        result: dict[str, list[str]] = {
            "added": [],
            "already_in_group": [],
            "removed": [],
            "not_in_group": [],
            "invalid": [],
            "not_found": [],
        }
        members = list(current)
        member_set = set(members)

        def norm(raw: Any) -> Optional[str]:
            if not isinstance(raw, str):
                result["invalid"].append(str(raw))
                return None
            v = normalize_value(raw)
            if not valid(v):
                result["invalid"].append(raw)
                return None
            return v

        seen: set[str] = set()
        for raw in remove:
            v = norm(raw)
            if v is None or v in seen:
                continue
            seen.add(v)
            if v in member_set:
                member_set.discard(v)
                result["removed"].append(v)
            else:
                result["not_in_group"].append(v)
        members = [m for m in members if m in member_set]

        candidates: list[str] = []
        seen = set()
        for raw in add:
            v = norm(raw)
            if v is None or v in seen:
                continue
            seen.add(v)
            if v in member_set:
                result["already_in_group"].append(v)
            else:
                candidates.append(v)
        if candidates:
            found = await self.repo.users_by_identity(
                s, tenant, identified_by, candidates
            )
            known = {u.identity(identified_by) for u in found}
            for v in candidates:
                if v in known:
                    members.append(v)
                    member_set.add(v)
                    result["added"].append(v)
                else:
                    result["not_found"].append(v)
        if len(members) > MAX_GROUP_MEMBERS:
            raise FeatureAccessError(
                400,
                "group_too_large",
                f"A group can have at most {MAX_GROUP_MEMBERS} members.",
            )
        return members, result

    async def create_group(self, tenant: str, actor: Actor, body: dict) -> dict:

        name = clean_name(body.get("name"))
        identified_by = body.get("identified_by")
        if identified_by not in IDENTIFIED_BY:
            raise FeatureAccessError(
                400, "invalid_request", "identified_by must be 'email' or 'user_id'."
            )
        exists = FeatureAccessError(
            409,
            "group_name_exists",
            f"A group called {name} already exists in {tenant}.",
        )
        try:
            async with self.repo.transaction() as s:
                tenant_uuid = await self._tenant_uuid(s, tenant)
                if await self.repo.group_name_taken(s, tenant, name):
                    raise exists
                members, result = await self._classify(
                    s, tenant, identified_by, [], body.get("identifier_value") or [], []
                )
                now = utc_now()
                row = self.repo.new_group(
                    id=uuid.uuid4(),
                    tenant_id=tenant,
                    name=name,
                    identified_by=identified_by,
                    identifier_value=members,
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
                    entity_type="group",
                    action="create",
                    entity_id=row.id,
                    entity_label=name,
                    summary=f"Created group {name} with {len(members)} members",
                    after={
                        "name": name,
                        "identified_by": identified_by,
                        "members_added": members,
                    },
                )
        except DuplicateRow:
            raise exists
        out = group_out(row)
        out["members_result"] = result
        return out

    async def update_group(
        self,
        tenant: str,
        actor: Actor,
        group_id: uuid.UUID,
        *,
        name: Optional[str],
        add: Sequence[Any],
        remove: Sequence[Any],
        expected_updated_at: datetime,
    ) -> dict:
        new_name = clean_name(name) if name is not None else None
        try:
            async with self.repo.transaction() as s:
                row = await self.repo.get_group(s, tenant, group_id, lock=True)
                if row is None:
                    raise not_found("group", str(group_id))
                if not same_instant(row.updated_at, expected_updated_at):
                    raise stale("group", row.updated_at)
                renamed = new_name is not None and new_name != row.name
                if renamed and await self.repo.group_name_taken(
                    s, tenant, new_name, exclude_id=row.id
                ):
                    raise FeatureAccessError(
                        409,
                        "group_name_exists",
                        f"A group called {new_name} already exists in {tenant}.",
                    )
                members, result = await self._classify(
                    s,
                    tenant,
                    row.identified_by,
                    list(row.identifier_value or ()),
                    add,
                    remove,
                )
                if renamed or result["added"] or result["removed"]:
                    tenant_uuid = await self._tenant_uuid(s, tenant)
                    old_name = row.name
                    if renamed:
                        row.name = new_name
                    row.identifier_value = members
                    row.updated_by = actor.email
                    row.updated_at = utc_now()
                    await s.flush()
                    parts = []
                    if renamed:
                        parts.append(f"Renamed to {new_name}")
                    if result["added"]:
                        parts.append(f"Added {len(result['added'])} members")
                    if result["removed"]:
                        parts.append(f"Removed {len(result['removed'])} members")
                    await self._audit(
                        s,
                        tenant_uuid,
                        actor,
                        entity_type="group",
                        action="update",
                        entity_id=row.id,
                        entity_label=row.name,
                        summary="; ".join(parts),
                        before={"name": old_name} if renamed else None,
                        after={
                            **({"name": new_name} if renamed else {}),
                            "members_added": result["added"],
                            "members_removed": result["removed"],
                        },
                    )
        except DuplicateRow:
            raise FeatureAccessError(
                409,
                "group_name_exists",
                f"A group called {new_name} already exists in {tenant}.",
            )
        return {
            "id": str(row.id),
            "name": row.name,
            "identified_by": row.identified_by,
            "member_count": len(row.identifier_value or ()),
            "members_result": result,
            "updated_by": row.updated_by,
            "updated_at": iso(row.updated_at),
        }

    async def delete_group(
        self,
        tenant: str,
        actor: Actor,
        group_id: uuid.UUID,
        expected_updated_at: datetime,
    ) -> None:
        async with self.repo.transaction() as s:
            row = await self.repo.get_group(s, tenant, group_id, lock=True)
            if row is None:
                raise not_found("group", str(group_id))
            if not same_instant(row.updated_at, expected_updated_at):
                raise stale("group", row.updated_at)
            in_use = await self.repo.features_using_groups(s, tenant, [row.id])
            if in_use:
                raise FeatureAccessError(
                    409,
                    "group_in_use",
                    "Remove this group from these features first.",
                    features=[
                        {"feature_key": f.feature_key, "name": f.name} for f in in_use
                    ],
                )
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
                entity_type="group",
                action="delete",
                entity_id=row.id,
                entity_label=row.name,
                summary=f"Deleted group {row.name}",
                before={
                    "name": row.name,
                    "identified_by": row.identified_by,
                    "member_count": len(row.identifier_value or ()),
                },
            )
