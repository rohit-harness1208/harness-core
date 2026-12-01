from typing import Optional, Union

from fastapi import HTTPException, Request

from .cognito import User
from .sessions import Cookies, Session, get_session_store


async def get_session(request: Request) -> Optional[Session]:
    """Get current session from cookie.

    Session validity is governed by the Redis TTL (10 days).
    The stored access_token is not used after login - it's only the user identity
    (session.user) that matters. Mobile clients manage their own token refresh
    via the /auth/refresh endpoint.
    """
    session_id = request.cookies.get(Cookies.COOKIE_NAME)
    if not session_id:
        return None

    session = await get_session_store().get(session_id)
    if not session or session.is_expired():
        if session:
            await get_session_store().delete(session_id)
        return None

    return session


async def get_current_user(request: Request) -> Optional[User]:
    """Get current user (if authenticated) - supports both cookies and Bearer tokens"""
    session = await get_session(request)
    if session:
        return session.user

    from .bearer_auth import get_user_from_bearer_token

    return await get_user_from_bearer_token(request)


# ========== FASTAPI DEPENDS-BASED AUTH DEPENDENCIES ==========


async def get_required_session(request: Request) -> Session:
    """
    FastAPI dependency: Get authenticated session (cookie-based only).
    Raises 401 if not authenticated.

    Usage: async def route(session: Session = Depends(get_required_session)):
    """
    session = await get_session(request)
    if not session:
        raise HTTPException(
            status_code=401,
            detail="Session authentication required",
            headers={"WWW-Authenticate": "Cookie"},
        )
    return session


async def get_optional_session(request: Request) -> Optional[Session]:
    """
    FastAPI dependency: Get optional session (cookie-based only).
    Returns None if not authenticated.

    Usage: async def route(session: Optional[Session] = Depends(get_optional_session)):
    """
    return await get_session(request)


async def get_required_user(request: Request) -> User:
    """
    FastAPI dependency: Get authenticated user (supports both cookies and Bearer tokens).
    Raises 401 if not authenticated.

    Usage: async def route(user: User = Depends(get_required_user)):
    """
    session = await get_session(request)
    if session:
        return session.user

    from .bearer_auth import get_user_from_bearer_token

    user = await get_user_from_bearer_token(request)
    if user:
        return user

    raise HTTPException(
        status_code=401,
        detail="Authentication required",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_optional_user(request: Request) -> Optional[User]:
    """
    FastAPI dependency: Get optional user (supports both cookies and Bearer tokens).
    Returns None if not authenticated.

    Usage: async def route(user: Optional[User] = Depends(get_optional_user)):
    """
    return await get_current_user(request)


async def get_session_or_user(request: Request) -> Union[Session, User]:
    """
    FastAPI dependency: Get either Session (cookie) or User (Bearer token).
    Prioritizes Session over User. Raises 401 if neither is available.

    Usage: async def route(auth: Union[Session, User] = Depends(get_session_or_user)):
        user = auth.user if isinstance(auth, Session) else auth
    """
    session = await get_session(request)
    if session:
        return session

    from .bearer_auth import get_user_from_bearer_token

    user = await get_user_from_bearer_token(request)
    if user:
        return user

    raise HTTPException(
        status_code=401,
        detail="Authentication required",
        headers={"WWW-Authenticate": "Bearer"},
    )
