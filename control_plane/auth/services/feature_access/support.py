"""People picker, test-as-user evaluation, rule schema.

Copied from ``feature_access/services/support_service.py``.
"""

from __future__ import annotations

from typing import Optional

from control_plane.auth.domain.feature_access.errors import FeatureAccessError
from control_plane.auth.domain.feature_access.evaluator import (
    evaluate_all,
)
from control_plane.auth.domain.feature_access.rules import (
    is_valid_user_id,
    normalize_value,
    rule_schema,
)
from control_plane.auth.services.feature_access.access import feature_def
from control_plane.auth.services.feature_access.common import (
    FeatureAccessServiceBase,
    user_out,
)


class SupportService(FeatureAccessServiceBase):
    async def search_users(self, tenant: str, q: str, limit: int) -> list[dict]:
        async with self.repo.transaction() as s:
            users = await self.repo.search_users(s, tenant, q.strip(), limit)
        return [user_out(u) for u in users]

    async def evaluate(
        self, tenant: str, *, email: Optional[str], user_id: Optional[str]
    ) -> dict:
        if user_id and not is_valid_user_id(user_id.strip()):
            raise FeatureAccessError(
                404, "user_not_found", f"No user with that user_id in {tenant}."
            )
        async with self.repo.transaction() as s:
            user = await self.repo.find_user(
                s,
                tenant,
                email=normalize_value(email) if email else None,
                user_id=user_id.strip().lower() if user_id else None,
            )
            if user is None:
                what = "email" if email else "user_id"
                raise FeatureAccessError(
                    404, "user_not_found", f"No user with that {what} in {tenant}."
                )
            rows = await self.repo.list_active_features(s, tenant)
            groups = await self.repo.groups_containing(
                s, tenant, [v for v in (user.email, user.user_id) if v]
            )
        decisions = evaluate_all(
            user, [feature_def(r) for r in rows], {g.id: g for g in groups}
        )
        return {
            "user": {
                "user_id": user.user_id,
                "email": user.email,
                "role": user.role,
                "persona": user.persona,
                "sub_ta": list(user.sub_ta),
            },
            "features": [d.explain() for d in decisions],
        }

    async def rule_schema(self, tenant: str) -> dict:
        async with self.repo.transaction() as s:
            personas = await self.repo.persona_codes(s, tenant)
            sub_tas = await self.repo.sub_ta_values(s, tenant)
        return rule_schema({"persona": personas, "sub_ta": sub_tas})
