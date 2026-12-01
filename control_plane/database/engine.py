"""Engines and transactions for the Harness Postgres database.

Nothing connects at import time: the engines are built from
``get_settings().database`` on first use and cached. A missing host, user
name or database name raises ``SettingsError`` at that point.

The sync engine is shared by the process. The async engine is one per thread,
because asyncpg connections are tied to the event loop that created them and
each SQS processor thread runs its own loop.

A SQLAlchemy ``Session`` is the unit of work: ``transaction()`` and
``async_transaction()`` commit when the block ends, roll back if it raises,
and close the session either way.
"""

from __future__ import annotations

import threading
import time
from contextlib import AbstractAsyncContextManager, AbstractContextManager
from functools import cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from control_plane.config import SettingsError, get_settings


def _url(drivername: str) -> URL:
    db = get_settings().database
    required = {
        "DATABASE_HOST": db.host,
        "DATABASE_USERNAME": db.username,
        "DATABASE_NAME": db.name,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise SettingsError(
            dict.fromkeys(missing, "required to connect to the database")
        )
    return URL.create(
        drivername,
        username=db.username,
        # Empty, not None, as before: a blank password is sent as blank.
        password=db.password.get_secret_value() if db.password else "",
        host=db.host,
        port=db.port,
        database=db.name,
    )


def _search_path() -> str | None:
    schema = get_settings().database.schema_name
    return f"{schema},public" if schema else None


@cache
def get_engine() -> Engine:
    """The process-wide sync (psycopg2) engine."""
    db = get_settings().database
    search_path = _search_path()
    return create_engine(
        _url("postgresql+psycopg2"),
        echo=db.echo,
        pool_pre_ping=True,
        pool_size=db.pool_size,
        max_overflow=db.max_overflow,
        pool_timeout=db.pool_timeout_seconds,
        pool_recycle=3600,
        connect_args={"options": f"-c search_path={search_path}"}
        if search_path
        else {},
    )


@cache
def _sessions() -> sessionmaker[Session]:
    return sessionmaker(get_engine(), autoflush=False)


_thread = threading.local()


def get_async_engine() -> AsyncEngine:
    """The calling thread's async (asyncpg) engine."""
    if not hasattr(_thread, "engine"):
        search_path = _search_path()
        _thread.engine = create_async_engine(
            _url("postgresql+asyncpg"),
            echo=get_settings().database.echo,
            pool_pre_ping=True,
            # One engine per thread, multiplied across pods: a pool would hold
            # idle connections and exhaust RDS, so connect per query instead.
            poolclass=NullPool,
            connect_args={"server_settings": {"search_path": search_path}}
            if search_path
            else {},
        )
    return _thread.engine


def _async_sessions() -> async_sessionmaker[AsyncSession]:
    if not hasattr(_thread, "sessions"):
        _thread.sessions = async_sessionmaker(
            get_async_engine(), autoflush=False, expire_on_commit=False
        )
    return _thread.sessions


def transaction() -> AbstractContextManager[Session]:
    """A new session inside a transaction that commits unless the block raises."""
    return _sessions().begin()


def async_transaction() -> AbstractAsyncContextManager[AsyncSession]:
    """Async ``transaction()``, on the calling thread's async engine."""
    return _async_sessions().begin()


def check_connection(max_retries: int = 5, retry_delay: int = 2) -> bool:
    """Run ``SELECT 1`` on the sync engine, retrying; for startup.

    Copied from ``libs.database.sync_session.check_database_connection``:
    ``max_retries`` attempts ``retry_delay`` seconds apart, then a plain
    ``Exception`` naming the last error.
    """
    for attempt in range(1, max_retries + 1):
        try:
            with get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as e:
            if attempt < max_retries:
                time.sleep(retry_delay)
            else:
                raise Exception(
                    f"Failed to connect to database after {max_retries} attempts. "
                    f"Last error: {e!s}"
                ) from e


async def dispose_engines() -> None:
    """Dispose the calling thread's async engine, as the API did at shutdown."""
    await get_async_engine().dispose()


def reset_engines() -> None:
    """Forget the cached engines (for tests); they are not disposed."""
    global _thread
    get_engine.cache_clear()
    _sessions.cache_clear()
    _thread = threading.local()
