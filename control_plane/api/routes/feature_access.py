"""``/feature_access`` (the app's flags) and ``/admin/feature_access`` (the
admin panel).

Copied from ``feature_access/routes/feature_access.py`` and
``feature_access/routes/admin/`` (``common``, ``features``, ``groups``,
``audit``, ``support``; one module, the handler names do not clash). Changes:

- ``GET /feature_access``: the caller is the ``CurrentUser`` (behind the
  ``protected`` group, as the old ACL middleware ran first); the tenant is
  auth's ``require_tenant``; the flags are auth's ``flags_for_user``.
- the admin routes mount in the ``fa_admin`` group: the signed-in user, the
  admin role (403, checked first) and the access password, as the old
  router-level ``require_admin`` (role, tenant, password, in that order). Like
  that router-level dependency, the gate answers before request validation
  (403 before 422). Each handler's ``AdminContext`` (tenant + actor) is
  ``get_fa_admin_context``; the service is auth's ``FeatureAccessAdmin``.
- the envelopes are the api middleware's ``StandardResponse`` copy.
"""

import uuid
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Query, Request, Response
from libs.data_models.feature_access.feature_access_models import (
    EvaluateBody,
    FeatureCreate,
    FeaturePatch,
    GroupCreate,
    GroupPatch,
)

from control_plane.api.middleware.response_transformer import StandardResponse
from control_plane.auth.dependencies import CurrentUser
from control_plane.auth.domain.feature_access.errors import FeatureAccessError
from control_plane.auth.services.access import require_tenant
from control_plane.auth.services.feature_access.access import flags_for_user
from control_plane.auth.services.feature_access.admin import (
    Actor,
    FeatureAccessAdminService,
)

# ---------- GET /feature_access (feature_access.routes.feature_access) ----------

feature_access_router = APIRouter(prefix="/feature_access", tags=["feature-access"])


@feature_access_router.get("")
@feature_access_router.get("/")
async def get_feature_access(user: CurrentUser, response: Response):
    tenant = require_tenant(user)  # AuthError -> the app's handler (the old 400)
    ctx, flags = await flags_for_user(user, tenant)
    # Per-user and changes whenever an admin edits a flag: never cache.
    response.headers["Cache-Control"] = "private, no-store"
    return {
        "tenant_id": tenant,
        "user_id": ctx.user_id,
        "features": flags,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }


# ---------- /admin/feature_access (feature_access.routes.admin) ----------

# Mounted in the ``fa_admin`` group (prefix ``/admin/feature_access``, the
# signed-in admin and the access password).
fa_admin_router = APIRouter(tags=["admin-feature-access"])

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200


@dataclass(frozen=True)
class AdminContext:
    tenant: str
    actor: Actor


def get_service() -> FeatureAccessAdminService:
    return FeatureAccessAdminService()


def client_ip(request: Request) -> Optional[str]:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else None


async def get_fa_admin_context(request: Request, user: CurrentUser) -> AdminContext:
    """The old ``require_admin``'s result (its checks are the group's)."""
    tenant = require_tenant(user)  # AuthError -> the app's handler (the old 400)
    return AdminContext(
        tenant=tenant,
        actor=Actor(
            email=(user.email or "").strip().lower(),
            sub=user.sub or "",
            role=user.role or "",
            ip=client_ip(request),
        ),
    )


require_admin = get_fa_admin_context


def paged(items: list, total: int, page: int, page_size: int) -> dict:
    return StandardResponse.paginated(items, total, page=page, limit=page_size)


# --- features (routes/admin/features.py) ---
@fa_admin_router.get("/features")
async def list_features(
    search: Optional[str] = Query(None),
    is_enabled: Optional[bool] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    items, total = await service.list_features(
        ctx.tenant,
        search=search,
        is_enabled=is_enabled,
        page=page,
        page_size=page_size,
    )
    return paged(items, total, page, page_size)


@fa_admin_router.post("/features", status_code=201)
async def create_feature(
    body: FeatureCreate,
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    return await service.create_feature(ctx.tenant, ctx.actor, body.model_dump())


@fa_admin_router.get("/features/{feature_key}")
async def get_feature(
    feature_key: str,
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    return await service.get_feature(ctx.tenant, feature_key)


@fa_admin_router.patch("/features/{feature_key}")
async def patch_feature(
    feature_key: str,
    body: FeaturePatch,
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    changes = {k: getattr(body, k) for k in body.model_fields_set if k != "updated_at"}
    for k in ("name", "is_enabled", "rule", "group_ids"):
        if k in changes and changes[k] is None:
            # Only ``description`` may be cleared with null.
            raise FeatureAccessError(400, "invalid_request", f"{k} cannot be null.")
    return await service.update_feature(
        ctx.tenant, ctx.actor, feature_key, changes, body.updated_at
    )


@fa_admin_router.delete("/features/{feature_key}", status_code=204)
async def delete_feature(
    feature_key: str,
    updated_at: datetime = Query(...),
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    await service.delete_feature(ctx.tenant, ctx.actor, feature_key, updated_at)
    return Response(status_code=204)


@fa_admin_router.get("/features/{feature_key}/users")
async def feature_users(
    feature_key: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    meta, items, total = await service.feature_users(
        ctx.tenant, feature_key, page=page, page_size=page_size
    )
    response = paged(items, total, page, page_size)
    response.update(meta)
    return response


# --- groups (routes/admin/groups.py) ---


@fa_admin_router.get("/groups")
async def list_groups(
    page: int = Query(1, ge=1),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    items, total = await service.list_groups(ctx.tenant, page=page, page_size=page_size)
    return paged(items, total, page, page_size)


@fa_admin_router.get("/groups/{group_id}")
async def get_group(
    group_id: uuid.UUID,
    search: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(100, ge=1, le=MAX_PAGE_SIZE),
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    group, members, total = await service.get_group(
        ctx.tenant, group_id, search=search, page=page, page_size=page_size
    )
    # One object with a paged nested list: StandardResponse.paginated pages
    # the members (``message.data`` + ``pagination``); the group itself goes
    # into ``message`` alongside them, so ``message.members`` is the page.
    response = StandardResponse.paginated(members, total, page=page, limit=page_size)
    response["message"] = {**group, "members": members}
    return response


@fa_admin_router.post("/groups", status_code=201)
async def create_group(
    body: GroupCreate,
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    return await service.create_group(ctx.tenant, ctx.actor, body.model_dump())


@fa_admin_router.patch("/groups/{group_id}")
async def patch_group(
    group_id: uuid.UUID,
    body: GroupPatch,
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    return await service.update_group(
        ctx.tenant,
        ctx.actor,
        group_id,
        name=body.name,
        add=body.add,
        remove=body.remove,
        expected_updated_at=body.updated_at,
    )


@fa_admin_router.delete("/groups/{group_id}", status_code=204)
async def delete_group(
    group_id: uuid.UUID,
    updated_at: datetime = Query(...),
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    await service.delete_group(ctx.tenant, ctx.actor, group_id, updated_at)
    return Response(status_code=204)


# --- audit (routes/admin/audit.py) ---


def _parse_bound(value: Optional[str], *, end: bool) -> Optional[datetime]:
    """``YYYY-MM-DD`` (whole day, inclusive) or a full ISO timestamp."""
    if not value:
        return None
    try:
        if len(value) == 10:
            d = date.fromisoformat(value)
            if end:
                d += timedelta(days=1)
            return datetime.combine(d, time.min, tzinfo=timezone.utc)
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        raise FeatureAccessError(
            400, "invalid_request", f"{'to' if end else 'from'} is not a date."
        )


@fa_admin_router.get("/audit")
async def get_audit(
    feature_key: Optional[str] = Query(None),
    group_id: Optional[str] = Query(None),
    actor: Optional[str] = Query(None),
    from_: Optional[str] = Query(None, alias="from"),
    to: Optional[str] = Query(None),
    cursor: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=MAX_PAGE_SIZE),
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    items, next_cursor = await service.audit(
        ctx.tenant,
        feature_key=feature_key,
        group_id=group_id,
        actor=actor,
        from_dt=_parse_bound(from_, end=False),
        to_dt=_parse_bound(to, end=True),
        cursor=cursor,
        limit=limit,
    )
    return StandardResponse.success(items, extra={"next_cursor": next_cursor})


# --- support (routes/admin/support.py) ---


@fa_admin_router.get("/users/search")
async def search_users(
    q: str = Query(..., min_length=1, max_length=200),
    limit: int = Query(20, ge=1, le=50),
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    return StandardResponse.success(await service.search_users(ctx.tenant, q, limit))


@fa_admin_router.post("/evaluate")
async def evaluate(
    body: EvaluateBody,
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    if bool(body.email) == bool(body.user_id):
        raise FeatureAccessError(
            400, "invalid_request", "Send exactly one of email or user_id."
        )
    return await service.evaluate(ctx.tenant, email=body.email, user_id=body.user_id)


@fa_admin_router.get("/rule-schema")
async def get_rule_schema(
    ctx: AdminContext = Depends(require_admin),
    service: FeatureAccessAdminService = Depends(get_service),
):
    return await service.rule_schema(ctx.tenant)


__all__ = ["fa_admin_router", "feature_access_router", "get_fa_admin_context"]
