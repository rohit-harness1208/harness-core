"""Generic service for reading/deleting saved Custom Target Lists.

Tenant-agnostic: scopes every operation to the authenticated account AND the
rep it is tagged to, plus the deployment tenant, delegating persistence to the
repository. Lists are written by the chat/voice ``build_target_list`` tool
(build + save); this service is the read/delete surface for the separate view
tab.

Rows are keyed on a composite owner id (backend #1416) that encodes two
dimensions into the free-text ``user_id`` column:

    user_id = "{account_sub}::{provider_user_id}"

- **acting account** (``account_sub`` = the authenticated ``User.sub``) —
  isolation: an admin viewing a rep gets their own sandbox and never
  reads/writes/deletes the real rep's rows.
- **tagged rep** (``provider_user_id`` / the HQ ``tam_user_id``) — which rep
  the list was built for.

The composite is produced by the shared ``compose_owner_key`` helper so this
REST path, the text/chat wiring (``agent.py``) and the voice/VAPI wiring
(``config.build_tool_args``) all yield the identical key for the same
account+rep and cannot drift.

Copied from ``target_lists/services/target_list_service.py``. Changes:

- persistence goes through ``RepTargetListRepository`` (``repo`` keeps the old
  function names, one transaction each) and the users lookup through
  ``UserHandleRepository``;
- the two refusals raise ``RequestRejected`` (same status and detail) instead
  of FastAPI's ``HTTPException``; the route turns it back into the same one;
- the tenant scope is the deployment's data tenant (``tenant_key()``), read
  when used instead of at import; ``User`` and the role names are the auth copies;
  ``compose_owner_key`` is this feature's copy of ``libs.target_lists``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, List, Optional

from libs.logging.logging import get_logger

from control_plane.database.engine import transaction
from control_plane.features.field_insights.domain.errors import RequestRejected
from control_plane.features.field_insights.domain.target_lists import (
    compose_owner_key,
)
from control_plane.features.field_insights.repositories.rep_target_lists import (
    RepTargetListRepository,
)
from control_plane.features.field_insights.repositories.users import (
    UserHandleRepository,
)
from control_plane.tenancy import tenant_key

if TYPE_CHECKING:  # the old module avoided importing auth at runtime
    from control_plane.auth import User

logger = get_logger(__name__)


def _in_transaction(name: str):
    def call(*args, **kwargs):
        with transaction() as db:
            return getattr(RepTargetListRepository(db), name)(*args, **kwargs)

    call.__name__ = name
    return call


# The old module imported ``rep_target_lists_repository as repo``; same names.
repo = SimpleNamespace(
    create=_in_transaction("create"),
    list_for_user=_in_transaction("list_for_user"),
    get_by_id=_in_transaction("get_by_id"),
    delete=_in_transaction("delete"),
)


def _tenant_scope() -> Optional[str]:
    """Tenant slug used to scope rows: the deployment's data tenant.

    Never None now (``tenant_key()`` is never empty); kept Optional for callers.
    """
    return tenant_key()


def _resolve_provider_user_id(user: User) -> Optional[str]:
    """Look up the rep's ``provider_user_id`` from the users table.

    The write path (build_target_list) keys lists on ``provider_user_id`` (the
    login handle, e.g. ``andak``). On some sessions the authenticated ``User``
    carries only ``sub``/``id`` and no ``provider_user_id``, so resolve it from
    the users table via ``id`` or ``auth_broker_sub`` (== ``User.sub``).
    """
    uid = getattr(user, "id", None)
    sub = getattr(user, "sub", None)
    if not uid and not sub:
        return None
    try:
        with transaction() as db:
            return UserHandleRepository(db).provider_user_id_for(uid, sub)
    except Exception as exc:  # never break the read on a lookup hiccup
        logger.warning("target_lists: provider_user_id resolution failed: %s", exc)
        return None


def _validate_tam_user_id_access(user: User, tam_user_id: str) -> None:
    """Gate viewing another rep's lists by ``tam_user_id``.

    Mirrors ``VapiProxyService._validate_tam_user_id_access`` (the same rule the
    build/save path uses): a rep may only pass their own ``provider_user_id``;
    HQ/admin roles may pass any TAM's. Raises 403 otherwise.
    """
    from control_plane.auth import Role as BASE_APPLICATION_ROLES

    if getattr(user, "provider_user_id", None) == tam_user_id:
        return
    allowed = getattr(user, "role", None) in {
        BASE_APPLICATION_ROLES.TENANT_ADMIN_USER.value,
        BASE_APPLICATION_ROLES.acme_ADMIN_USER.value,
        BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value,
    }
    if not allowed:
        raise RequestRejected(
            status_code=403,
            detail="Access denied: you don't have permission to view another rep's target lists",
        )


def _account_sub(user: User) -> Optional[str]:
    """The acting-account dimension of the composite key.

    ``User.sub`` (the Cognito sub), falling back to the users-table ``id`` when
    a session carries no sub — matching the account id the workflow/voice paths
    use (``user.sub or user.id``; see ``routes/workflow.py`` and
    ``vapi_proxy_service``), so REST/text/voice compose the identical key.
    """
    return getattr(user, "sub", None) or getattr(user, "id", None)


def _provider_tag(user: User, tam_user_id: Optional[str]) -> Optional[str]:
    """The rep-tag dimension of the composite key.

    HQ/admin users viewing a specific TAM pass ``tam_user_id`` (the TAM's
    ``provider_user_id`` — gated by ``_validate_tam_user_id_access``). Otherwise
    the caller's own ``provider_user_id``, resolved from the users table when the
    session doesn't carry it, so REST reads match how the workflow stores lists.
    """
    tam = (tam_user_id or "").strip()
    if tam:
        _validate_tam_user_id_access(user, tam)
        return tam
    return getattr(user, "provider_user_id", None) or _resolve_provider_user_id(user)


def _owner_id_for_write(user: User, tam_user_id: Optional[str]) -> Optional[str]:
    """The single composite ``user_id`` a saved list is written under.

    ``"{account_sub}::{provider_tag}"`` — identical to what the read/delete path
    scopes by and to what ``build_target_list(save_as=...)`` persists for the
    same account+rep. ``None`` (fail closed) when either dimension is missing.
    """
    return compose_owner_key(_account_sub(user), _provider_tag(user, tam_user_id))


def _effective_candidate_ids(user: User, tam_user_id: Optional[str]) -> List[str]:
    """Composite owner key(s) to scope the read/delete to.

    A single composite ``"{account_sub}::{provider_tag}"``; an empty list (no
    rows) when either dimension is missing, so a partial identity can never fall
    back to a rep-only scope that would leak across accounts.
    """
    key = compose_owner_key(_account_sub(user), _provider_tag(user, tam_user_id))
    return [key] if key else []


class TargetListService:
    """Read/delete saved target lists for the authenticated rep."""

    @staticmethod
    def list_target_lists(
        user: User, tam_user_id: Optional[str] = None
    ) -> List[dict[str, Any]]:
        return repo.list_for_user(
            _effective_candidate_ids(user, tam_user_id), tenant_id=_tenant_scope()
        )

    @staticmethod
    def save_target_list(
        user: User,
        name: str,
        snapshot: dict[str, Any],
        filter_spec: Optional[dict[str, Any]] = None,
        count: Optional[int] = None,
        tam_user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Persist a previewed target list via an explicit (non-LLM) action.

        Stores the previewed card payload verbatim as the snapshot, under the
        composite ``{account_sub}::{provider_tag}`` owner key (the tag is the
        caller's own rep, or the ``tam_user_id`` the HQ/admin caller is viewing —
        same gate as read/delete). Mirrors the write ``build_target_list``
        performs, so a button-saved list is indistinguishable from an
        LLM-saved one. ``filter_spec`` is stored as provenance.
        """
        owner_id = _owner_id_for_write(user, tam_user_id)
        if not owner_id:
            raise RequestRejected(
                status_code=400,
                detail="Cannot save target list: no user context available.",
            )
        # Rows live under "target_list" in the card/snapshot payload (matching
        # what build_target_list persists); fall back to "rows" and the card's
        # own count so hcp_count is never wrongly 0.
        snap = snapshot or {}
        rows = snap.get("target_list") or snap.get("rows") or []
        hcp_count = (
            count
            if count is not None
            else (len(rows) if rows else snap.get("count") or 0)
        )
        # Preview cards embed filter_spec on the card, so fall back to it when a
        # client posts the snapshot without a top-level filter_spec — otherwise
        # the summary's filterSpec column is null while the spec hides in JSON.
        effective_filter_spec = filter_spec or snap.get("filter_spec")
        return repo.create(
            user_id=owner_id,
            tenant_id=_tenant_scope(),
            name=name,
            filter_spec=effective_filter_spec,
            snapshot=snapshot,
            hcp_count=hcp_count,
        )

    @staticmethod
    def get_target_list(
        user: User, list_id: str, tam_user_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        return repo.get_by_id(
            list_id,
            _effective_candidate_ids(user, tam_user_id),
            tenant_id=_tenant_scope(),
        )

    @staticmethod
    def delete_target_list(
        user: User, list_id: str, tam_user_id: Optional[str] = None
    ) -> bool:
        return repo.delete(
            list_id,
            _effective_candidate_ids(user, tam_user_id),
            tenant_id=_tenant_scope(),
        )
