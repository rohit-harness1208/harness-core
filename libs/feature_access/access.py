"""Evaluate feature access for the signed-in user, and ``require_feature``.

Both ``GET /api/feature_access`` and :func:`require_feature` go through
:func:`flags_for_user`, so the app's copy of a flag and the backend gate that
protects the same route cannot disagree.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from fastapi import HTTPException, Request

from libs.commons.admin_gate import require_tenant
from libs.commons.auth.dependencies import get_required_user
from libs.feature_access.evaluator import (
    FeatureDef,
    UserContext,
    flags_for,
)
from libs.feature_access.rules import is_valid_user_id, normalize_value
from libs.logging.logging import get_logger

logger = get_logger(__name__)


def _repo():
    # Imported lazily: the repository pulls in the DB session module, which
    # reads DB env at import time.
    from libs.database.feature_access_repository import FeatureAccessRepository

    return FeatureAccessRepository()


def feature_def(row: Any) -> FeatureDef:
    return FeatureDef(
        id=row.id,
        feature_key=row.feature_key,
        name=row.name,
        is_enabled=bool(row.is_enabled),
        group_ids=tuple(row.group_ids or ()),
        rule=row.rule or {},
    )


async def load_user_context(repo: Any, s: Any, user: Any, tenant: str) -> UserContext:
    """The session user as rules see them: ``users.id``, email, role, and the
    persona / sub-TAs from ``persona_mapping`` (not carried in the session).
    Falls back to what the session knows when the user has no ``users`` row
    in this tenant, so they still get anything targeted at their email."""
    session_id = str(getattr(user, "id", "") or "")
    email = normalize_value(getattr(user, "email", "") or "")
    ctx = None
    if is_valid_user_id(session_id):
        ctx = await repo.find_user(s, tenant, user_id=session_id)
    if ctx is None and email:
        ctx = await repo.find_user(s, tenant, email=email)
    if ctx is not None:
        return ctx
    return UserContext(
        user_id=session_id,
        email=email,
        tenant_id=tenant,
        role=getattr(user, "role", None),
    )


async def flags_for_user(
    user: Any, tenant: str, repo: Optional[Any] = None
) -> tuple[UserContext, dict[str, bool]]:
    """Every active feature of ``tenant`` → on/off for ``user``. Three small
    queries: the user, the tenant's features, the groups the user is in."""
    repo = repo or _repo()
    async with repo.transaction() as s:
        ctx = await load_user_context(repo, s, user, tenant)
        rows = await repo.list_active_features(s, tenant)
        groups = await repo.groups_containing(
            s, tenant, [v for v in (ctx.email, normalize_value(ctx.user_id)) if v]
        )
    features = [feature_def(r) for r in rows]
    return ctx, flags_for(ctx, features, {g.id: g for g in groups})


def require_feature(feature_key: str) -> Callable:
    """FastAPI dependency: 403 unless ``feature_key`` is on for the caller.

    Usage::

        @router.get("/thing")
        async def thing(user: User = Depends(require_feature("is_thing_enabled"))):
            ...

    A key that does not exist (or was deleted) is off. Fails closed: an error
    while evaluating is a 403, never an accidental allow.
    """

    async def _dependency(request: Request):
        user = await get_required_user(request)
        tenant = require_tenant(user)
        try:
            _ctx, flags = await flags_for_user(user, tenant)
        except Exception:
            logger.exception("feature access check failed: %s", feature_key)
            flags = {}
        if not flags.get(feature_key, False):
            raise HTTPException(
                status_code=403,
                detail=f"Access denied: feature '{feature_key}' is not enabled.",
            )
        return user

    return _dependency
