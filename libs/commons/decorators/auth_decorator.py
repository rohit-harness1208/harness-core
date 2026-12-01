import warnings
from functools import wraps
from typing import Callable

from fastapi import HTTPException, Request

from libs.commons.auth.dependencies import get_session


def authenticated():
    """
    DEPRECATED: Use FastAPI Depends instead.

    Replace:
        @authenticated()
        async def route(request: Request):

    With:
        from libs.commons.auth.dependencies import get_required_user
        async def route(user: User = Depends(get_required_user)):

    Decorator that requires authentication (supports cookies and Bearer tokens)
    """
    warnings.warn(
        "The @authenticated() decorator is deprecated. Use FastAPI Depends instead: "
        "async def route(user: User = Depends(get_required_user))",
        DeprecationWarning,
        stacklevel=2,
    )

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(request: Request, *args, **kwargs):
            session = await get_session(request)

            # If no session, try Bearer token
            if not session:
                from libs.commons.auth.bearer_auth import get_user_from_bearer_token

                user = await get_user_from_bearer_token(request)
                if not user:
                    raise HTTPException(
                        status_code=401,
                        detail="Authentication required",
                        headers={"WWW-Authenticate": "Bearer"},
                    )

            return await func(request, *args, **kwargs)

        return wrapper

    return decorator


def optional_auth():
    """Decorator for optional authentication"""

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(request: Request, *args, **kwargs):
            # Just call the function - get_current_user() will handle the session check
            return await func(request, *args, **kwargs)

        return wrapper

    return decorator
