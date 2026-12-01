"""
Admin Panel Notification Routes

Provides admin-specific notification management endpoints.

Copied from ``admin/routes/notification.py`` (the first admin routes to move;
the other admin routes join this file as their features move) and, since
phase 7, ``feature_extract_admin/routes/feature_extract.py`` (the
``/admin/feature-extracts`` section at the end, through ``Analytics``). Same paths,
methods, status codes and bodies. Changes: ``CurrentUser`` (behind the
``protected`` group) instead of ``get_required_user``; each permission
decorator is now the same ``require_scope(...)`` check, awaited first thing in
the handler (so, as with the decorator, request validation runs first: an
invalid request is 422 even for a refused user);
the work goes through ``Notifications`` (``get_notifications``, which keeps the
old lazily created services); ``StandardResponse`` comes from the api's copy
of the response transformer.
"""

import asyncio
from datetime import date
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from libs.data_models.feature_extract.feature_extract_models import (
    FeatureFileUploadRequest,
)
from libs.data_models.notification.notification_models import (
    AdminBulkNotificationRequest,
    AdminBulkNotificationResponse,
    AdminNotificationHistoryRequest,
    AdminUsersListResponse,
    SystemVariableResponse,
    SystemVariablesListResponse,
)
from libs.logging.logging import get_logger
from pydantic import BaseModel, Field, ValidationError

from control_plane.api.dependencies import (
    get_admin,
    get_analytics,
    get_call_logging,
    get_notifications,
    get_user_management,
)
from control_plane.api.middleware.response_transformer import StandardResponse
from control_plane.auth import UserManagement
from control_plane.auth.dependencies import (
    CurrentUser,
    OptionalUser,
    get_access_service,
    require_scope,
)
from control_plane.auth.services.access import (
    CRM_OVERVIEW_FLAG_KEY,
    FEATURE_EXTRACT_MANAGEMENT_FLAG_KEY,
    AccessService,
    require_system_admin,
    require_tenant,
)
from control_plane.features.admin import (
    Admin,
    InvalidStoragePathError,
    StorageNotConfiguredError,
    StorageObjectNotFoundError,
    StorageScopeNotFoundError,
)
from control_plane.features.analytics import Analytics
from control_plane.features.analytics.services import feature_extract_admin as svc
from control_plane.features.call_logging import (
    SESSION_STATUS_FILTERS,
    STUCK_WINDOW_NOTE,
    USER_SORT_ORDER_BY,
    CallLogging,
)
from control_plane.features.notifications import (
    MessageMap,
    NotificationConfig,
    NotificationMethod,
    Notifications,
)
from control_plane.tenancy import tenant_key

logger = get_logger(__name__)
admin_notification_router = APIRouter(
    prefix="/admin/notification", tags=["admin-notification"]
)

NotificationsDep = Annotated[Notifications, Depends(get_notifications)]


AccessDep = Annotated[AccessService, Depends(get_access_service)]


def _scope(scope: str, error_message: str):
    """The old ``PermissionManager(scope, "NOTIFICATION", error_message)``.

    Awaited by the handler (``await check(scope_user, access)``), not used as a
    route dependency: the old decorator wrapped the handler, so FastAPI
    validated the request first and an invalid request got 422 before a
    refused user got 403.
    """
    return require_scope(scope, "NOTIFICATION", error_message)


_LIST_VARIABLES = _scope("list", "You dont have permission to list variables.")
_LIST_USERS = _scope("list", "You dont have permission to list users.")
_LIST_HISTORY = _scope("list", "You dont have permission to list history.")
_SEND = _scope("send", "You dont have permission to send notifications.")


@admin_notification_router.get(
    "/variables",
    response_model=SystemVariablesListResponse,
)
async def get_system_variables(
    notifications: NotificationsDep,
    scope_user: OptionalUser,
    access: AccessDep,
) -> SystemVariablesListResponse:
    """
    Get list of available system variables for notification templates.
    """
    await _LIST_VARIABLES(scope_user, access)
    try:
        variables = notifications.system_variables()

        variable_responses = [
            SystemVariableResponse(
                key=var["key"],
                type=var["type"],
                description=var["description"],
                source=var["source"],
            )
            for var in variables
        ]

        return SystemVariablesListResponse(variables=variable_responses)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting system variables: {e}")
        raise HTTPException(
            status_code=500, detail=f"Error retrieving system variables: {str(e)}"
        )


@admin_notification_router.get(
    "/users",
    response_model=AdminUsersListResponse,
)
async def get_notification_users(
    notifications: NotificationsDep,
    scope_user: OptionalUser,
    access: AccessDep,
) -> AdminUsersListResponse:
    """
    Get list of users available for bulk notifications.

    Returns users from TAM seeder data enriched with Cognito information.
    Only returns users who have both TAM data and Cognito accounts.
    """
    await _LIST_USERS(scope_user, access)
    try:
        # Get users from service
        result = notifications.admin_users()

        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting notification users: {e}")
        raise HTTPException(
            status_code=500, detail=f"Error retrieving notification users: {str(e)}"
        )


@admin_notification_router.get(
    "/history",
)
async def get_notification_history(
    user: CurrentUser,
    notifications: NotificationsDep,
    scope_user: OptionalUser,
    access: AccessDep,
    page: int = 1,
    page_size: int = 20,
    user_id: str = None,
    status: str = None,
    date_from: str = None,
    date_to: str = None,
):
    """
    Get paginated notification history with filtering.

    Allows super admins to view past notifications sent through the system
    with filtering by user, status, and date range.

    Args:
        page: Page number (1-based)
        page_size: Number of results per page (1-100)
        user_id: Optional filter by specific user ID
        status: Optional filter by status (queued, sent, failed)
        date_from: Optional start date filter (ISO format)
        date_to: Optional end date filter (ISO format)

    Returns:
        Paginated list of notification history
    """
    await _LIST_HISTORY(scope_user, access)
    try:
        # Create request object
        history_request = AdminNotificationHistoryRequest(
            page=page,
            page_size=page_size,
            user_id=user_id,
            status=status,
            date_from=date_from,
            date_to=date_to,
        )

        # Get notification history from service
        result = notifications.admin_history(history_request)

        logger.debug(
            f"Admin {user.email} requested notification history - "
            f"page {page}, returned {len(result.notifications)} notifications"
        )

        # Convert notifications to dict format for the response transformer
        notifications_dict = [
            notification.model_dump() for notification in result.notifications
        ]

        # Use StandardResponse.paginated which matches the transformer pattern
        return StandardResponse.paginated(
            data=notifications_dict,
            total=result.pagination["total"],
            page=result.pagination["page"],
            limit=result.pagination["limit"],
            code=200,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting notification history: {e}")
        raise HTTPException(
            status_code=500, detail=f"Error retrieving notification history: {str(e)}"
        )


@admin_notification_router.post(
    "/send",
    response_model=AdminBulkNotificationResponse,
)
async def send_bulk_notification(
    request: AdminBulkNotificationRequest,
    user: CurrentUser,
    notifications: NotificationsDep,
    scope_user: OptionalUser,
    access: AccessDep,
) -> AdminBulkNotificationResponse:
    """
    Send bulk notifications to multiple users.

    This endpoint allows admins to send notifications to multiple users at once.
    Supports template variables including system variables like {{user_name}}, {{user_email}}.

    Args:
        request: Bulk notification request with users, title, message, variables, channels
        user: Authenticated admin user

    Returns:
        Response with enqueue status and results
        :param request:
        :param req:
    """
    await _SEND(scope_user, access)
    try:
        if not request.users:
            raise HTTPException(status_code=400, detail="No users provided")

        # Initialize enqueue service
        enqueue_service = notifications.enqueuer()

        # Map channel strings to notification methods
        methods = []
        for channel in request.channels:
            if channel.lower() == "in_app":
                methods.append(NotificationMethod.IN_APP)
            elif channel.lower() == "push":
                methods.append(NotificationMethod.PUSH)
            # Add other channels as they become available

        if not methods:
            raise HTTPException(
                status_code=400, detail="No valid notification channels provided"
            )

        logger.debug(
            f"Admin {user.email} sending bulk notification to {len(request.users)} users"
        )

        # Create single notification config with list of users (processor will handle the bulk)
        config = NotificationConfig(
            user_id=request.users,  # Pass the entire list
            title=request.title,
            message=request.message,
            event_id=MessageMap.CUSTOM_NOTIFICATION,
            save=request.save,
            references=request.variables,  # Pass custom variables as references
            allow_duplicates=True,
        )

        try:
            # Enqueue single message with bulk users - processor will iterate
            response = enqueue_service.enqueue(
                config=config, methods=methods, delay_seconds=0
            )

            if response and response.get("MessageId"):
                logger.info(
                    f"Bulk notification enqueued by {user.email}: MessageId {response['MessageId']}"
                )

                return AdminBulkNotificationResponse(
                    success=True,
                    total_users=len(request.users),
                    enqueued_count=len(request.users),
                    failed_count=0,
                    message_ids=[response["MessageId"]],
                    errors=[],
                )
            else:
                error_msg = "Failed to enqueue bulk notification: No MessageId returned"
                logger.error(error_msg)

                return AdminBulkNotificationResponse(
                    success=False,
                    total_users=len(request.users),
                    enqueued_count=0,
                    failed_count=len(request.users),
                    message_ids=[],
                    errors=[error_msg],
                )

        except Exception as enqueue_error:
            error_msg = f"Failed to enqueue bulk notification: {str(enqueue_error)}"
            logger.error(error_msg)

            return AdminBulkNotificationResponse(
                success=False,
                total_users=len(request.users),
                enqueued_count=0,
                failed_count=len(request.users),
                message_ids=[],
                errors=[error_msg],
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error sending bulk notification: {e}")
        raise HTTPException(
            status_code=500, detail=f"Error sending bulk notification: {str(e)}"
        )


# ---------- /admin/feature-extracts (feature_extract_admin.routes.feature_extract) ----------
#
# Admin Feature Extract (JSON) management — view, validate, upload, back up.
# Auth mirrors the CRM Overview / storage-browser routes: the ``admin.system``
# scope, an explicit system-admin role check, and its own tenant flag
# ``is_feature_extract_management_enabled`` (404 when off). Unknown use_cases
# also answer 404, so neither answer confirms the surface exists.
#
# Changes from the old file: the scope decorator is the same ``require_scope``
# awaited first in each handler; ``_guard`` takes the ``CurrentUser`` (the old
# ``get_required_user(request)`` after the decorator) and the auth copies of
# the admin gate (``require_system_admin``, ``require_tenant``,
# ``AccessService.require_feature_enabled``); the work goes through
# ``Analytics``.

feature_extract_router = APIRouter(
    prefix="/admin/feature-extracts", tags=["admin-feature-extracts"]
)

AnalyticsDep = Annotated[Analytics, Depends(get_analytics)]

_PERMISSION_ERROR = "You don't have permission to manage feature extraction files."
_MANAGE_SYSTEM = require_scope("manage_system", "ADMIN", _PERMISSION_ERROR)


async def _guard(user, access: AccessService) -> tuple:
    """Role check + feature flag (after the scope check), in that order."""
    require_system_admin(user)
    tenant = require_tenant(user)
    await access.require_feature_enabled(
        FEATURE_EXTRACT_MANAGEMENT_FLAG_KEY,
        tenant,
        user,
        label="Feature extract management",
    )
    return user, tenant


# The body is read by the handler, after the gates, instead of by FastAPI
# before them: an unauthenticated or non-admin caller's body is never parsed,
# and an oversized one is cut off while streaming rather than read in full.
_BODY_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {"schema": FeatureFileUploadRequest.model_json_schema()}
        },
    }
}


async def _read_payload(request: Request) -> FeatureFileUploadRequest:
    ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype != "application/json":
        raise HTTPException(
            status_code=415, detail="Send the file as application/json."
        )
    too_large = HTTPException(
        status_code=413,
        detail=f"Request body is larger than {svc.MAX_REQUEST_BYTES} bytes.",
    )
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > svc.MAX_REQUEST_BYTES:
        raise too_large
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > svc.MAX_REQUEST_BYTES:
            raise too_large
        chunks.append(chunk)
    try:
        data = svc.loads_strict(b"".join(chunks))
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=f"Request body is not valid JSON: {exc}"
        )
    try:
        return FeatureFileUploadRequest.model_validate(data)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors())


def _map_error(exc: Exception) -> HTTPException:
    if isinstance(exc, svc.UnknownUseCaseError):
        return HTTPException(status_code=404, detail="Feature file not found")
    if isinstance(exc, svc.FeatureFileNotFoundError):
        return HTTPException(status_code=404, detail="Feature file not found")
    if isinstance(exc, svc.InvalidBackupNameError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, svc.InvalidFeatureFileError):
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, svc.FeatureFileTooLargeError):
        return HTTPException(status_code=413, detail=str(exc))
    if isinstance(exc, svc.StaleFeatureFileError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, svc.FeatureExtractNotConfiguredError):
        logger.error("feature extract admin misconfigured: %s", exc)
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=500, detail="Unexpected error")


_HANDLED = (
    svc.UnknownUseCaseError,
    svc.FeatureFileNotFoundError,
    svc.InvalidBackupNameError,
    svc.InvalidFeatureFileError,
    svc.FeatureFileTooLargeError,
    svc.StaleFeatureFileError,
    svc.FeatureExtractNotConfiguredError,
)


@feature_extract_router.get("/files")
@feature_extract_router.get("/files/")
async def list_feature_files(
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
):
    """Every configured use_case with the state of its JSON in S3."""
    await _MANAGE_SYSTEM(scope_user, access)
    _user, tenant = await _guard(user, access)
    try:
        listing = await analytics.list_feature_files(tenant)
    except _HANDLED as exc:
        raise _map_error(exc)
    return listing.model_dump()


@feature_extract_router.get("/files/{use_case}")
async def get_feature_file(
    use_case: str,
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
):
    """The current JSON for one use_case, plus its schema validation."""
    await _MANAGE_SYSTEM(scope_user, access)
    _user, tenant = await _guard(user, access)
    try:
        content = await analytics.get_feature_file(tenant, use_case)
    except _HANDLED as exc:
        raise _map_error(exc)
    return content.model_dump()


@feature_extract_router.post("/files/{use_case}/validate", openapi_extra=_BODY_OPENAPI)
async def validate_feature_file(
    request: Request,
    use_case: str,
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
):
    """Dry run: validate a candidate JSON without writing anything."""
    await _MANAGE_SYSTEM(scope_user, access)
    _user, tenant = await _guard(user, access)
    payload = await _read_payload(request)
    try:
        validation = await analytics.validate_feature_file(
            tenant, use_case, payload.content
        )
    except _HANDLED as exc:
        raise _map_error(exc)
    return validation.model_dump()


@feature_extract_router.put("/files/{use_case}", openapi_extra=_BODY_OPENAPI)
async def upload_feature_file(
    request: Request,
    use_case: str,
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
):
    """Replace one use_case's JSON. The current object is copied to the
    backups prefix first; an invalid file never reaches S3."""
    await _MANAGE_SYSTEM(scope_user, access)
    user, tenant = await _guard(user, access)
    payload = await _read_payload(request)
    try:
        result = await analytics.put_feature_file(
            tenant,
            use_case,
            payload.content,
            uploaded_by=(getattr(user, "email", None) or "").strip().lower() or None,
            expected_etag=payload.expected_etag,
        )
    except _HANDLED as exc:
        raise _map_error(exc)
    return result.model_dump()


@feature_extract_router.get("/files/{use_case}/backups")
async def list_feature_file_backups(
    use_case: str,
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
):
    """Backups of one use_case's JSON, newest first."""
    await _MANAGE_SYSTEM(scope_user, access)
    _user, tenant = await _guard(user, access)
    try:
        listing = await analytics.list_feature_backups(tenant, use_case)
    except _HANDLED as exc:
        raise _map_error(exc)
    return listing.model_dump()


@feature_extract_router.get("/files/{use_case}/backups/{backup_name}")
async def get_feature_file_backup(
    use_case: str,
    backup_name: str,
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    analytics: AnalyticsDep,
):
    """One backup's JSON. Restoring is an upload of this content."""
    await _MANAGE_SYSTEM(scope_user, access)
    _user, tenant = await _guard(user, access)
    try:
        content = await analytics.get_feature_backup(tenant, use_case, backup_name)
    except _HANDLED as exc:
        raise _map_error(exc)
    return content.model_dump()


# ---------- /admin/user-management (admin.routes.user_management) ----------
#
# Provides endpoints for admin users to manage (list, create, update, delete)
# users in the system. Access is controlled via PermissionManager using USER
# scopes.
#
# Changes from the old file: each scope decorator is the same
# ``require_scope`` awaited first in the handler; the caller is the
# ``CurrentUser`` (the old ``get_required_user(request)`` after the
# decorator); the work goes through auth's ``UserManagement`` (the copied
# service). Users are managed in the deployment's data tenant
# (``tenant_key()``), not the caller's token ``tenant_id``; a caller without a
# token tenant is still refused, as before.

user_management_router = APIRouter(
    prefix="/admin/user-management", tags=["admin-user-management"]
)

UserManagementDep = Annotated[UserManagement, Depends(get_user_management)]

_UM_LIST_USERS = require_scope(
    "list", "USER", "You don't have permission to list users."
)
_UM_VIEW_ROLES = require_scope(
    "read", "USER", "You don't have permission to view roles."
)
_UM_VIEW_PERSONAS = require_scope(
    "read", "USER", "You don't have permission to view personas."
)
_UM_CREATE_USERS = require_scope(
    "create", "USER", "You don't have permission to create users."
)
_UM_UPDATE_USERS = require_scope(
    "update", "USER", "You don't have permission to update users."
)
_UM_REFRESH_DIRECTORY = require_scope(
    "read", "USER", "You don't have permission to refresh the TAM directory."
)
_UM_DELETE_USERS = require_scope(
    "delete", "USER", "You don't have permission to delete users."
)


class CreateUserRequest(BaseModel):
    provider_user_id: str = Field(..., min_length=1, max_length=100)
    email_id: Optional[str] = Field(None, max_length=255)


def _require_tenant(user) -> str:
    """The deployment's data tenant; 400 if the caller has no tenant."""
    if not user.tenant_id:
        raise HTTPException(
            status_code=400, detail="Tenant context missing from session"
        )
    return tenant_key()


def _client_ip(request: Request) -> str | None:
    """Best-effort extraction of the client IP from the request."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client:
        return request.client.host
    return None


@user_management_router.get("/users")
async def get_users(
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    users: UserManagementDep,
):
    """List users for the admin's tenant, filtered by role visibility."""
    await _UM_LIST_USERS(scope_user, access)
    tenant = _require_tenant(user)

    found = await asyncio.to_thread(users.list_users_for_tenant, tenant, user.role)
    return {"users": found, "count": len(found)}


@user_management_router.get("/roles")
async def get_roles(
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    users: UserManagementDep,
):
    """List assignable roles for the admin's tenant (filtered by admin privileges)."""
    await _UM_VIEW_ROLES(scope_user, access)
    tenant = _require_tenant(user)

    roles = await asyncio.to_thread(users.get_roles_for_tenant, tenant, user.role)
    return {"roles": roles}


@user_management_router.get("/personas")
async def get_personas(
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    users: UserManagementDep,
):
    """List all personas for the admin's tenant."""
    await _UM_VIEW_PERSONAS(scope_user, access)
    tenant = _require_tenant(user)

    personas = await asyncio.to_thread(users.list_personas_for_tenant, tenant)
    return {"personas": personas}


@user_management_router.post("/users")
async def add_user(
    request: Request,
    body: CreateUserRequest,
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    users: UserManagementDep,
):
    """
    Add a new user to the users table.

    Required fields: provider_user_id.
    Optional fields: email_id.
    Role is always 'user', status is always 'active', persona is always 'tam'.

    The tenant is inferred from the authenticated admin's session.
    """
    await _UM_CREATE_USERS(scope_user, access)
    tenant = _require_tenant(user)

    ip = _client_ip(request)
    audit_base = dict(
        actor_user_id=user.sub,
        actor_role=user.role or "",
        actor_ip=ip,
    )

    try:
        created = await asyncio.to_thread(
            users.create_user,
            tenant_name=tenant,
            provider_user_id=body.provider_user_id,
            role_name="user",
            admin_role=user.role,
            email_id=body.email_id,
            status="active",
            persona="tam",
        )
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error creating user: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to create user")

    try:
        await asyncio.to_thread(
            users.log_audit_event,
            tenant_id=created["tenant_id"],
            event_type="USER_CREATE",
            action="CREATE",
            target_user_id=created["id"],
            details={
                "provider_user_id": created["provider_user_id"],
                "email_id": created.get("email_id"),
                "role_name": created["role_name"],
                "persona": created.get("persona"),
            },
            **audit_base,
        )
    except Exception:
        logger.error("Audit logging failed for USER_CREATE", exc_info=True)

    created.pop("tenant_id", None)
    return {"message": "User created successfully", "user": created}


class UpdateUserRequest(BaseModel):
    provider_user_id: Optional[str] = Field(None, min_length=1, max_length=100)
    email_id: Optional[str] = Field(None, max_length=255)
    app_access_status: Optional[str] = Field(None, max_length=50)


@user_management_router.patch("/users/{user_id}")
async def patch_user(
    request: Request,
    user_id: str,
    body: UpdateUserRequest,
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    users: UserManagementDep,
):
    """
    Update an existing user's fields. Only provided (non-null) fields are changed.

    Updatable fields: provider_user_id, email_id, role_name, status, persona, app_access_status.
    """
    await _UM_UPDATE_USERS(scope_user, access)
    tenant = _require_tenant(user)

    payload = body.model_dump(exclude_none=True)
    if not payload:
        raise HTTPException(status_code=400, detail="No fields to update")

    ip = _client_ip(request)
    audit_base = dict(
        actor_user_id=user.sub,
        actor_role=user.role or "",
        actor_ip=ip,
    )

    try:
        updated = await asyncio.to_thread(
            users.update_user,
            tenant_name=tenant,
            user_id=user_id,
            admin_role=user.role,
            **payload,
        )
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error updating user: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to update user")

    try:
        await asyncio.to_thread(
            users.log_audit_event,
            tenant_id=updated["tenant_id"],
            event_type="USER_UPDATE",
            action="UPDATE",
            target_user_id=updated["id"],
            details={"changed_fields": updated.get("changed_fields", {})},
            **audit_base,
        )
    except Exception:
        logger.error("Audit logging failed for USER_UPDATE", exc_info=True)

    updated.pop("tenant_id", None)
    updated.pop("changed_fields", None)
    return {"message": "User updated successfully", "user": updated}


@user_management_router.post("/refresh-tam-directory")
async def refresh_tam_directory(
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    users: UserManagementDep,
):
    """Reload the TAM directory from S3 (dim_tam.csv). Call after a data sync."""
    await _UM_REFRESH_DIRECTORY(scope_user, access)
    tenant = _require_tenant(user)
    count = await asyncio.to_thread(users.user_directory(tenant).load_user_directory)
    return {
        "message": "TAM directory refreshed successfully",
        "tam_count": count,
    }


@user_management_router.delete("/users/{user_id}")
async def remove_user(
    request: Request,
    user_id: str,
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    users: UserManagementDep,
):
    """Delete a user by UUID. Only deletes users within the admin's own tenant."""
    await _UM_DELETE_USERS(scope_user, access)
    tenant = _require_tenant(user)

    ip = _client_ip(request)
    audit_base = dict(
        actor_user_id=user.sub,
        actor_role=user.role or "",
        actor_ip=ip,
    )

    try:
        deleted = await asyncio.to_thread(
            users.delete_user,
            tenant_name=tenant,
            user_id=user_id,
            admin_role=user.role,
        )
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error deleting user: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to delete user")

    try:
        await asyncio.to_thread(
            users.log_audit_event,
            tenant_id=deleted["tenant_id"],
            event_type="USER_DELETE",
            action="DELETE",
            target_user_id=deleted["id"],
            details={
                "provider_user_id": deleted["provider_user_id"],
                "email_id": deleted.get("email_id"),
                "role_name": deleted.get("role_name"),
                "persona": deleted.get("persona"),
            },
            **audit_base,
        )
    except Exception:
        logger.error("Audit logging failed for USER_DELETE", exc_info=True)

    deleted.pop("tenant_id", None)
    return {"message": "User deleted successfully", "user": deleted}


# ---------- /admin/crm-overview (crm_overview.routes.crm_overview) ----------
#
# CRM Overview — three read-only, system-admin-only admin endpoints.
#
# Thin routes: parse and validate params, apply the three gates (ACL scope,
# explicit system-admin role, tenant feature flag), and wrap the service's
# result in the house envelope. All metric logic lives in the service, all SQL
# in the repository (both call logging's now).
#
# Changes from the old file: the scope decorator is the same ``require_scope``
# awaited first in each handler; ``_crm_guard`` takes the ``CurrentUser`` and
# the auth copies of the admin gate; the work goes through ``CallLogging``.

crm_overview_router = APIRouter(
    prefix="/admin/crm-overview", tags=["admin-crm-overview"]
)

CallLoggingDep = Annotated[CallLogging, Depends(get_call_logging)]

MIN_SEARCH_LENGTH = 2
_VIEW_CRM_OVERVIEW = require_scope(
    "manage_system", "ADMIN", "You don't have permission to view the CRM overview."
)


async def _crm_guard(user, access: AccessService) -> tuple:
    """Role check + feature flag (after the scope check), in that order."""
    require_system_admin(user)
    tenant = require_tenant(user)
    await access.require_feature_enabled(
        CRM_OVERVIEW_FLAG_KEY, tenant, user, label="CRM Overview"
    )
    return user, tenant


def _require_ordered_dates(start_date: date, end_date: date) -> None:
    if start_date > end_date:
        raise HTTPException(
            status_code=400,
            detail="start_date must be on or before end_date.",
        )


def _validate_sort(sort: str) -> str:
    if sort not in USER_SORT_ORDER_BY:
        raise HTTPException(
            status_code=400,
            detail="sort must be one of: " + ", ".join(sorted(USER_SORT_ORDER_BY)),
        )
    return sort


def _validate_status(status: str | None) -> str | None:
    if status is None:
        return None
    normalized = status.strip().upper()
    if normalized not in SESSION_STATUS_FILTERS:
        raise HTTPException(
            status_code=400,
            detail="status must be one of: " + ", ".join(SESSION_STATUS_FILTERS),
        )
    return normalized


def _validate_search(q: str | None) -> str | None:
    if q is None:
        return None
    trimmed = q.strip()
    if not trimmed:
        return None
    if len(trimmed) < MIN_SEARCH_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"q must be at least {MIN_SEARCH_LENGTH} characters.",
        )
    return trimmed


@crm_overview_router.get("/summary")
@crm_overview_router.get("/summary/")
async def get_crm_overview_summary(
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    call_logging: CallLoggingDep,
    start_date: date = Query(..., description="Start date (inclusive), YYYY-MM-DD."),
    end_date: date = Query(..., description="End date (inclusive), YYYY-MM-DD."),
    stuck_after_minutes: int = Query(
        15, ge=1, le=1440, description="Minutes in PROCESSING before a row is stuck."
    ),
):
    """Submitted and stuck-in-processing counts, each with its own predicate."""
    await _VIEW_CRM_OVERVIEW(scope_user, access)
    # Gates before param validation, so a caller the feature is disabled for
    # gets the same 404 whatever they pass.
    _user, tenant = await _crm_guard(user, access)
    _require_ordered_dates(start_date, end_date)
    return await call_logging.overview_summary(
        tenant,
        start_date=start_date,
        end_date=end_date,
        stuck_after_minutes=stuck_after_minutes,
    )


@crm_overview_router.get("/users")
@crm_overview_router.get("/users/")
async def get_crm_overview_users(
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    call_logging: CallLoggingDep,
    start_date: date = Query(..., description="Start date (inclusive), YYYY-MM-DD."),
    end_date: date = Query(..., description="End date (inclusive), YYYY-MM-DD."),
    stuck_after_minutes: int = Query(
        15, ge=1, le=1440, description="Minutes in PROCESSING before a row is stuck."
    ),
    page: int = Query(1, ge=1),
    limit: int = Query(25, ge=1, le=100),
    sort: str = Query(
        "submitted_desc",
        description="submitted_desc | submitted_asc | stuck_desc | name_asc",
    ),
):
    """Submit counts per call owner, paginated."""
    await _VIEW_CRM_OVERVIEW(scope_user, access)
    _user, tenant = await _crm_guard(user, access)
    _require_ordered_dates(start_date, end_date)
    sort_key = _validate_sort(sort)
    rows, total = await call_logging.overview_users(
        tenant,
        start_date=start_date,
        end_date=end_date,
        stuck_after_minutes=stuck_after_minutes,
        sort=sort_key,
        page=page,
        limit=limit,
    )
    return StandardResponse.paginated(rows, total, page=page, limit=limit)


@crm_overview_router.get("/sessions")
@crm_overview_router.get("/sessions/")
async def get_crm_overview_sessions(
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    call_logging: CallLoggingDep,
    start_date: date = Query(..., description="Start date (inclusive), YYYY-MM-DD."),
    end_date: date = Query(..., description="End date (inclusive), YYYY-MM-DD."),
    stuck_after_minutes: int = Query(
        15, ge=1, le=1440, description="Minutes in PROCESSING before a row is stuck."
    ),
    session_id: str | None = Query(
        None,
        description="Exact session id; a value under 12 chars matches as a prefix.",
    ),
    q: str | None = Query(
        None, description="Search over user email / first / last name."
    ),
    status: str | None = Query(
        None, description="One of " + ", ".join(SESSION_STATUS_FILTERS)
    ),
    page: int = Query(1, ge=1),
    limit: int = Query(25, ge=1, le=100),
):
    """Per-session CRM state. Each row carries the audit location that opens the
    storage browser (or nothing, when the row isn't addressable) and
    ``crm_call_url``, the deep link to the call's own CRM record (null when the
    row has no external call id or the tenant configured no URL template)."""
    await _VIEW_CRM_OVERVIEW(scope_user, access)
    _user, tenant = await _crm_guard(user, access)
    _require_ordered_dates(start_date, end_date)
    status_filter = _validate_status(status)
    search = _validate_search(q)
    rows, total = await call_logging.overview_sessions(
        tenant,
        start_date=start_date,
        end_date=end_date,
        stuck_after_minutes=stuck_after_minutes,
        session_id=(session_id or "").strip() or None,
        q=search,
        status=status_filter,
        page=page,
        limit=limit,
    )
    response = StandardResponse.paginated(rows, total, page=page, limit=limit)
    # State the window that was actually applied. The STUCK filter deliberately
    # ignores the date range so the drill-down can reach every row the summary's
    # lifetime stuck count includes; saying so here keeps that from being a
    # silent special case the caller has to discover.
    response["window"] = {
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "applied": status_filter != "STUCK",
        "note": STUCK_WINDOW_NOTE if status_filter == "STUCK" else None,
    }
    return response


# ---------- /admin/storage (storage_browser.routes.storage) ----------
#
# Changes from the old file: the scope decorator is the same ``require_scope``
# awaited first in each handler; ``_storage_guard`` takes the ``CurrentUser``
# and the auth copies of the admin gate; the work goes through ``Admin``.

storage_router = APIRouter(prefix="/admin/storage", tags=["admin-storage"])

AdminDep = Annotated[Admin, Depends(get_admin)]

_SCOPE_NOT_FOUND = "Storage scope not found"
_BROWSE_STORAGE = require_scope(
    "manage_system", "ADMIN", "You don't have permission to browse storage."
)


async def _storage_guard(user, access: AccessService):
    """Role check + feature flag (after the scope check), in that order."""
    require_system_admin(user)
    tenant = require_tenant(user)
    await access.require_feature_enabled(
        CRM_OVERVIEW_FLAG_KEY, tenant, user, label="Storage browser"
    )
    return user


@storage_router.get("/list")
@storage_router.get("/list/")
async def list_storage(
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    admin: AdminDep,
    scope: str = Query(..., description="Registry scope name, e.g. 'crm-audit'."),
    path: str = Query("", description="Path relative to the scope root."),
    cursor: str | None = Query(
        None, description="Opaque cursor from a previous response's next_cursor."
    ),
    limit: int = Query(200, ge=1, le=1000, description="Max entries per page."),
):
    """One level of one scope, lazily. Cursor-paginated."""
    await _BROWSE_STORAGE(scope_user, access)
    await _storage_guard(user, access)
    try:
        listing = await admin.list_storage(scope, path=path, cursor=cursor, limit=limit)
    except StorageScopeNotFoundError:
        raise HTTPException(status_code=404, detail=_SCOPE_NOT_FOUND)
    except InvalidStoragePathError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except StorageNotConfiguredError as exc:
        logger.error("storage browser misconfigured: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))
    return listing.model_dump()


@storage_router.get("/object")
@storage_router.get("/object/")
async def get_storage_object(
    user: CurrentUser,
    scope_user: OptionalUser,
    access: AccessDep,
    admin: AdminDep,
    scope: str = Query(..., description="Registry scope name, e.g. 'crm-audit'."),
    path: str = Query(..., description="Path of the object, relative to the scope."),
):
    """Exactly one presigned GET, minted on click, plus the object's metadata."""
    await _BROWSE_STORAGE(scope_user, access)
    await _storage_guard(user, access)
    try:
        obj = await admin.get_storage_object(scope, path)
    except StorageScopeNotFoundError:
        raise HTTPException(status_code=404, detail=_SCOPE_NOT_FOUND)
    except InvalidStoragePathError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except StorageObjectNotFoundError:
        raise HTTPException(status_code=404, detail="Object not found")
    except StorageNotConfiguredError as exc:
        logger.error("storage browser misconfigured: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))
    return obj.model_dump()
