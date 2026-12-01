"""GET /api/v1/{tenant_name}/{crm_name}/reps/calls — partner-facing CRM
call-history read API. See "acme <> iConnect - AIDA Voice Call History
API" for the reference contract (response envelope, field derivations,
error codes) this was built against.

Auth is X-CRMREAD-API-KEY only (partner_api/auth.py) — no Cognito/session
auth. This router's prefix must also be listed in app.py's ACLMiddleware
excluded_paths, or ACLMiddleware's own (unrelated) auth resolution still
runs ahead of this check.

tenant_name/crm_name are path parameters, not resolved from server-side env —
this endpoint may be reached by more than one partner/CRM combination over
time, and the URL itself should say which one a given request is for.
crm_name is validated against known CRM connections (404 CRM_NOT_FOUND if
unrecognized) but does NOT scope the crm_call_records lookup itself — see
crm_calls_service.list_rep_calls' docstring for why.

Responses are constructed as the exact final envelope (code/success/message,
plus count/pagination at the top level) and returned directly: this makes
ResponseTransformerMiddleware skip re-wrapping (it already no-ops on any body
that already has 'code' and 'success' keys), so no exclusion entry is needed
there.

Copied from ``partner_api/routes/crm_calls.py``. Changes: the key check is the
``partner`` router group's (``require_partner_api_key``, auth's copy of
``verify_crm_read_api_key``; the group also carries the ``/v1`` prefix); the
work goes through ``CallLogging.list_rep_calls``.
"""

from datetime import date
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_call_logging
from control_plane.features.call_logging import (
    DEFAULT_LIMIT,
    DEFAULT_PAGE,
    MAX_LIMIT,
    CallLogging,
    InvalidEmailError,
    RepNotFoundError,
    UnknownCrmError,
)

logger = get_logger(__name__)

# Mounted in the ``partner`` group (``/v1`` + the partner key check).
partner_router = APIRouter(tags=["partner-crm-reads"])

CallLoggingDep = Annotated[CallLogging, Depends(get_call_logging)]


@partner_router.get("/{tenant_name}/{crm_name}/reps/calls")
def get_rep_calls(
    tenant_name: str,
    crm_name: str,
    call_logging: CallLoggingDep,
    email: Optional[str] = Query(
        None, description="Rep's email. Omit to return calls for all reps."
    ),
    start_date: Optional[date] = Query(
        None, description="Filter: calls created on/after this date."
    ),
    end_date: Optional[date] = Query(
        None, description="Filter: calls created on/before this date."
    ),
    page: int = Query(DEFAULT_PAGE, ge=1),
    limit: int = Query(DEFAULT_LIMIT, ge=1, le=MAX_LIMIT),
) -> JSONResponse:
    try:
        result = call_logging.list_rep_calls(
            tenant_name, crm_name, email, start_date, end_date, page, limit
        )
    except InvalidEmailError:
        logger.warning("partner CRM-read: malformed email param %r", email)
        return JSONResponse(
            status_code=400,
            content={
                "code": 400,
                "success": False,
                "message": "Invalid email",
                "error": {"error_code": "INVALID_EMAIL"},
            },
        )
    except RepNotFoundError:
        logger.warning("partner CRM-read: no rep found for email %r", email)
        return JSONResponse(
            status_code=404,
            content={
                "code": 404,
                "success": False,
                "message": "Rep not found",
                "error": {"error_code": "REP_NOT_FOUND"},
            },
        )
    except UnknownCrmError:
        logger.warning("partner CRM-read: unrecognized crm_name %r", crm_name)
        return JSONResponse(
            status_code=404,
            content={
                "code": 404,
                "success": False,
                "message": "CRM connection not found",
                "error": {"error_code": "CRM_NOT_FOUND"},
            },
        )

    return JSONResponse(
        status_code=200,
        content={
            "code": 200,
            "success": True,
            "message": {"calls": result["calls"]},
            "count": result["count"],
            "pagination": result["pagination"],
        },
    )


__all__ = ["partner_router"]
