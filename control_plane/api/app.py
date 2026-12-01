"""The FastAPI app: middleware, error handlers, lifespan and every router.

Copied from ``src/app.py`` (the app, its middleware and lifespan) without the
global ``ACLMiddleware``: access is decided by the router groups in
``api/routers.py`` (every route, the client packs' own included, is in one).
The only place routers are mounted.
"""

from __future__ import annotations

import asyncio
import signal
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from libs.commons.api_error import ApiError, api_error_handler
from libs.logging.logging import get_logger
from libs.sentry import SentryMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from control_plane.agent.kernel import current_kernel
from control_plane.api import client_routers as clients
from control_plane.api import routers
from control_plane.api.dependencies import get_chat, get_live_calls
from control_plane.api.middleware.request_logging import RequestLoggingMiddleware
from control_plane.api.middleware.response_transformer import (
    ResponseTransformerMiddleware,
)
from control_plane.api.middleware.security_headers import SecurityHeadersMiddleware
from control_plane.api.routes.adaptive_approvals import adaptive_approvals_router
from control_plane.api.routes.admin import (
    admin_notification_router,
    crm_overview_router,
    feature_extract_router,
    storage_router,
    user_management_router,
)
from control_plane.api.routes.analytics import (
    dashboard_router,
    metrics_router,
    scorecard_router,
)
from control_plane.api.routes.auth import auth_protected_router, auth_public_router
from control_plane.api.routes.call_logging import crm_v2_router
from control_plane.api.routes.call_logging_v1 import crm_v1_router
from control_plane.api.routes.feature_access import (
    fa_admin_router,
    feature_access_router,
)
from control_plane.api.routes.feedback import feedback_router
from control_plane.api.routes.field_insights import (
    alignments_router,
    hcp_router,
    hcp_v2_router,
    io_alerts_router,
    rep_dashboard_router,
    target_lists_router,
)
from control_plane.api.routes.notifications import notifications_router
from control_plane.api.routes.partner import partner_router
from control_plane.api.routes.preferences import preferences_router
from control_plane.api.routes.proxy import proxy_router
from control_plane.api.routes.sessions import sessions_router, sessions_v2_router
from control_plane.api.routes.tenant import (
    tenant_protected_router,
    tenant_public_router,
)
from control_plane.api.routes.voice import (
    dictation_router,
    live_call_router,
    vapi_webhook_router,
    web_call_router,
)
from control_plane.api.routes.workflow import workflow_router, workflow_tools_router
from control_plane.auth import RoleSeedingService
from control_plane.auth.dependencies import AuthError, auth_error_handler
from control_plane.config import get_settings
from control_plane.database.engine import check_connection, dispose_engines
from control_plane.features.call_logging import CallLogging
from control_plane.features.field_insights import FieldInsights
from control_plane.features.voice import serves_live_calls
from control_plane.prompts.provider import BasePromptProvider
from control_plane.prompts.validate import check as check_prompts
from control_plane.tenancy import (
    FlagLookupError,
    get_tenant_context,
    load_client_config,
    load_extensions,
)

logger = get_logger(__name__)

# CORS origins when ALLOWED_ORIGINS is not set, as before.
DEFAULT_ALLOWED_ORIGINS = ("http://localhost:3000",)

# The old CrmV2LookupError's response (an HTTPException, so FastAPI rendered it
# as {"detail": ...} and ResponseTransformer wrapped it).
FLAG_LOOKUP_DETAIL = "CRM availability could not be checked. Please retry."


async def flag_lookup_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """503 with ``Retry-After: 5``: CRM eligibility is unknown, not off."""
    return JSONResponse(
        status_code=503,
        content={"detail": FLAG_LOOKUP_DETAIL},
        headers={"Retry-After": "5"},
    )


def check_client() -> None:
    """Fail the boot on a broken client, not the first request after it.

    New (not in ``src/app.py``): builds the cached ``TenantContext``, so an
    unknown ``TENANT_NAME`` or a bad ``clients/<x>/config.yaml`` stops startup,
    then checks the deployed client's prompt files. Only this client's: each
    client deploys alone, and every client's prompts are checked in tests.
    """
    context = get_tenant_context()
    check_prompts([client_prompt_provider(context.name)])


def client_prompt_provider(tenant: str) -> BasePromptProvider:
    """``tenant``'s prompt provider, from the client's extension registry: the
    same lookup the features use (``tenancy.get_extensions``)."""
    return load_extensions(tenant).get(BasePromptProvider)


_WARMUPS: set[asyncio.Task] = (
    set()
)  # keeps background start-up tasks alive until they finish


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # ── Startup ──
    check_connection()
    check_client()
    # The agent's plugins (config.yaml names): an unknown one fails here.
    current_kernel().check()

    # Initialize and load TAM data
    settings = get_settings()
    tenant_id = settings.deployment.tenant_name
    if tenant_id:
        # The client's user directory (its pack's registered one).
        from control_plane.tenancy import client_user_directory

        await client_user_directory(tenant_id).load()
    RoleSeedingService.from_settings().seed_default_roles()
    if tenant_id:
        # build the data catalog's index in the background, so no user's first chat waits for it
        from control_plane.agent.runtime.adaptive_catalog import warm_catalog

        _WARMUPS.add(
            task := asyncio.get_running_loop().create_task(warm_catalog(tenant_id))
        )
        task.add_done_callback(_WARMUPS.discard)

    # Close SSE streams early on SIGTERM/SIGINT so Uvicorn does not hang in
    # "Waiting for connections to close".  The ASGI lifespan shutdown event
    # fires *after* that wait, so it is too late.  By intercepting the signal
    # we schedule graceful_shutdown() on the event loop; it executes during
    # Uvicorn's 0.1 s sleep iterations in the connection-drain loop.  The
    # original handler (Uvicorn's asyncio wakeup) still fires via
    # set_wakeup_fd, so the server proceeds with its normal shutdown.
    loop = asyncio.get_running_loop()

    if settings.api.asyncio_debug:
        loop.slow_callback_duration = 0.5
        logger.info("asyncio debug mode enabled: slow_callback_duration=0.5s")

    streaming_bus = get_chat().streaming_bus

    for sig in (signal.SIGTERM, signal.SIGINT):
        prev = signal.getsignal(sig)

        def _make_handler(previous):
            def _handler(signum, frame):
                loop.call_soon_threadsafe(
                    loop.create_task, streaming_bus.graceful_shutdown()
                )
                if callable(previous) and previous not in (
                    signal.SIG_DFL,
                    signal.SIG_IGN,
                ):
                    previous(signum, frame)

            return _handler

        signal.signal(sig, _make_handler(prev))

    yield

    # ── Shutdown ──

    await streaming_bus.graceful_shutdown()
    # Close this process's live voice calls (their server-side controllers).
    await get_live_calls().aclose()

    from libs.workflow.langfuse_client import flush_langfuse

    flush_langfuse()

    await dispose_engines()


def _add_middleware(app: FastAPI) -> None:
    """The old middleware, same arguments, minus ``ACLMiddleware``.

    The last one added is the outermost, so a request passes through:
    CORS -> ResponseTransformer -> RequestLogging -> Sentry -> SecurityHeaders
    -> ProxyHeaders -> the route. Error handlers run inside all of them, so
    ResponseTransformer still wraps auth errors.
    """
    settings = get_settings()
    app.add_middleware(
        ProxyHeadersMiddleware, trusted_hosts=list(settings.api.trusted_proxy_hosts)
    )

    # Security headers middleware - adds HSTS and other security headers
    app.add_middleware(
        SecurityHeadersMiddleware,
        hsts_max_age=31536000,  # 1 year - browsers will remember to use HTTPS
        hsts_include_subdomains=True,  # Apply HSTS to all subdomains
        hsts_preload=False,  # Set to True only if submitting to browser preload lists
    )

    app.add_middleware(
        SentryMiddleware,
        excluded_paths=[
            "/",
            "/health",
            "/favicon.ico",
            "/docs",
            "/openapi.json",
        ],
        capture_body=False,
    )

    app.add_middleware(
        RequestLoggingMiddleware,
        skip_paths=[
            "/",
            "/health",
            "/favicon.ico",
            "/api/vapi/webhook",
            "/api/notification/list",
        ],
    )

    app.add_middleware(
        ResponseTransformerMiddleware,
        excluded_paths=[
            "/api/workflow/tools",  # Workflow tool invocations (called by VAPI)
            "/api/call/web",  # VAPI SDK proxy - must return raw response
            "/api/proxy",  # Generic HTTP proxy - must return raw upstream response
        ],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.auth.allowed_origins or DEFAULT_ALLOWED_ORIGINS),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


async def health():
    """Health check"""
    return {
        "status": "healthy",
        "service": "acme Harness Backend",
        "version": "1.0.4",
        "environment": get_settings().deployment.environment,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# Core routes a client opts into (``PROVIDER_ROUTES`` in its pack), mounted
# only when the client's provider loads (see ``api/client_routers.py``). The
# labels are the old routers' package names, as in the old logs. The route
# modules are named, not imported: they load inside the provider check.
PROVIDER_ROUTES = {
    "territory": clients.ProviderRoute(
        "smart_routing",
        FieldInsights.smart_routing_provider,
        "control_plane.api.routes.field_insights.territory",
        "territory_router",
    ),
    "alerts": clients.ProviderRoute(
        "alerts",
        FieldInsights.alerts_source_provider,
        "control_plane.api.routes.field_insights.alerts",
        "alerts_router",
    ),
}


def _include_routers(app: FastAPI) -> None:
    """Every router under ``/api``. Order decides which route answers a path
    two routes could match; every such pair keeps today's order (checked in
    ``tests/unit/control_plane/api/test_control_plane_api_endpoint_parity.py``).
    """
    # The old app imported the CRM writer here, which parsed CRM_WRITE_TIMEOUT_S
    # with float(): a bad value stops the API from starting, as before.
    CallLogging.check_write_timeout()
    tenant = get_settings().deployment.tenant_name.strip().lower()
    pack = clients.client_pack(tenant)

    # The moved routes, each in its group (today's paths /api/auth/...,
    # /api/tenant/...): the group's prefix and dependencies apply.
    for group, router in (
        (routers.public, auth_public_router),
        (routers.protected, auth_protected_router),
        (routers.public, tenant_public_router),
        (routers.protected, tenant_protected_router),
        # voice (old legacy lines vapi.routes.vapi and vapi.routes.vapi_proxy,
        # first in the old order)
        (routers.public, vapi_webhook_router),
        (routers.protected, web_call_router),
        (routers.protected, dictation_router),
        # live voice calls (new): only for a client whose voice connector
        # starts live browser sessions (connectors.voice: gpt_live)
        *(((routers.protected, live_call_router),) if serves_live_calls() else ()),
        # chat turns and voice tools (old legacy lines workflow.routes.workflow and
        # workflow.routes.tools, before the session lines)
        (routers.protected, workflow_router),
        (routers.public, workflow_tools_router),
        # conversations (old legacy lines, in their old order)
        (routers.protected, sessions_router),
        (routers.protected, sessions_v2_router),
        (routers.protected, feedback_router),
        # notifications (old legacy line notification.routes.notification sat
        # between feedback and user_preferences)
        (routers.protected, notifications_router),
        (routers.protected, preferences_router),
        # analytics (old legacy lines analytics.routes.dashboard, metrics and
        # scorecard, before rep_dashboard; the client's analytics routers come
        # after every legacy router, as before)
        (routers.protected, dashboard_router),
        (routers.protected, metrics_router),
        (routers.protected, scorecard_router),
        # field insights: rep dashboard (old legacy line rep_dashboard.routes
        # .rep_dashboard, after the analytics lines, before admin)
        (routers.protected, rep_dashboard_router),
        # admin notifications (old legacy line admin.routes.notification, before
        # the call logging lines)
        (routers.protected, admin_notification_router),
        # admin user management (old legacy line admin.routes.user_management,
        # right after admin.routes.notification)
        (routers.protected, user_management_router),
        # feature access (old legacy lines feature_access.routes.admin, then
        # feature_access.routes.feature_access, after user management)
        (routers.fa_admin, fa_admin_router),
        (routers.protected, feature_access_router),
        # admin feature extracts (old legacy line feature_extract_admin.routes
        # .feature_extract, after the other admin lines, before call logging)
        # admin CRM Overview and storage browser (old legacy lines
        # crm_overview.routes.crm_overview and storage_browser.routes.storage,
        # just before feature_extract_admin)
        (routers.protected, crm_overview_router),
        (routers.protected, storage_router),
        (routers.protected, feature_extract_router),
        # call logging (old legacy lines integrations.routes.integration and
        # integrations.v2.routes.crm, in their old order)
        (routers.protected, crm_v1_router),
        (routers.protected, crm_v2_router),
        # field insights (old legacy lines hcp, hcp_v2, alignments_v2,
        # target_lists, then the client's territory/alerts routers, then
        # io_alerts — in their old order)
        (routers.protected, hcp_router),
        (routers.protected, hcp_v2_router),
        (routers.protected, alignments_router),
        (routers.protected, target_lists_router),
        *(
            (routers.protected, router)
            for router in clients.provider_routers(pack, tenant, PROVIDER_ROUTES)
        ),
        (routers.protected, io_alerts_router),
        # the generic proxy (old legacy line proxy.routes.proxy, before
        # partner_api; its key is checked in the handler, after validation)
        (routers.public, proxy_router),
        # partner CRM reads (old legacy line partner_api.routes.crm_calls; its
        # own key dependency is the partner group's)
        (routers.partner, partner_router),
        # the client pack's own routers, last, as before. They sat behind the
        # old ACL decision (``legacy_access``); none of their paths was on its
        # skip list, so that decision is the protected group's.
        *(
            (routers.protected, router)
            for router in clients.client_routers(pack, tenant)
        ),
    ):
        app.include_router(
            router, prefix=f"/api{group.prefix}", dependencies=group.dependencies
        )
    for group in routers.GROUPS:
        app.include_router(group, prefix="/api")
    # the approval routes belong to clients on the adaptive agent (their config.yaml
    # says so); every other client keeps exactly its own endpoints
    if get_settings().adaptive_trust.enabled and _uses_adaptive(tenant):
        app.include_router(
            adaptive_approvals_router,
            prefix=f"/api{routers.protected.prefix}",
            dependencies=routers.protected.dependencies,
        )


def _uses_adaptive(tenant: str) -> bool:
    try:
        return load_client_config(tenant).adaptive_enabled
    except Exception:  # a tenant without a client config file
        return False


def create_app(groups: Sequence[APIRouter] | None = None) -> FastAPI:
    """The API app. ``groups`` replaces every router (for tests): only those
    are mounted, under ``/api``."""
    environment = get_settings().deployment.environment
    app = FastAPI(
        title="acme Harness Backend",
        description=f"Running in {environment} environment",
        version="2.0.0",
        lifespan=lifespan,
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
        redirect_slashes=False,
    )
    _add_middleware(app)

    # AuthError with a code (the access password) -> the ApiError envelope.
    app.add_exception_handler(AuthError, auth_error_handler)
    # ApiError (e.g. FeatureAccessError, the access-password gate) -> house error
    # envelope with a machine-readable error.code. Legacy routers raise it.
    app.add_exception_handler(ApiError, api_error_handler)
    app.add_exception_handler(FlagLookupError, flag_lookup_error_handler)

    if groups is None:
        _include_routers(app)
    else:
        for group in groups:
            app.include_router(group, prefix="/api")

    app.add_api_route("/", health, methods=["GET"])
    return app
