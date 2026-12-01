"""The router groups: who may call a route is decided by the group it is in.

They replace the old global ``ACLMiddleware`` (see the auth/ page of the
"Harness Modular Refactor" Notion page). Each group carries auth's dependencies
once, at router level; ``api/app.py`` mounts every group under ``/api``.

- ``public``: no authentication (``/auth/callback``, ``/auth/logout``,
  ``/tenant/details``).
- ``protected``: a signed-in user who passes the old ACL rules.
- ``partner``: the partner CRM-read key for ``{tenant_name}`` (``/v1``).
- ``voice``: the VAPI webhook secret or the voice-vendor headers.
- ``fa_admin``: a signed-in admin plus the access password, role first
  (``/admin/feature_access``).

Built once, at import: FastAPI runs a dependency once per request only when
it is the same function object.
"""

from fastapi import APIRouter, Depends

from control_plane.auth.dependencies import (
    get_current_user,
    require_access_password,
    require_partner_api_key,
    require_voice_webhook_secret,
)

public = APIRouter()
protected = APIRouter(dependencies=[Depends(get_current_user)])
partner = APIRouter(prefix="/v1", dependencies=[Depends(require_partner_api_key)])
voice = APIRouter(dependencies=[Depends(require_voice_webhook_secret)])
fa_admin = APIRouter(
    prefix="/admin/feature_access",
    dependencies=[Depends(get_current_user), Depends(require_access_password)],
)

GROUPS: tuple[APIRouter, ...] = (public, protected, partner, voice, fa_admin)
