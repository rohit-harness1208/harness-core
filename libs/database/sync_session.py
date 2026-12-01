"""
Synchronous and asynchronous database sessions for Alembic-managed tables.

Sync (psycopg2):
- Alembic migrations (require sync connection)
- CRUD via get_sync_db and SyncSessionLocal

Async (asyncpg):
- AsyncSessionLocal and get_async_db for async endpoints/repos.
- The async engine is **thread-local** because asyncpg connections are bound
  to the event loop they were created on.  In the processor app each SQS
  processor runs in its own thread with its own persistent event loop, so
  sharing a single engine across threads causes
  "attached to a different loop" errors.
"""

import os
import threading
import time
from typing import AsyncGenerator, Generator

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

load_dotenv()


def get_database_url() -> str:
    """Build PostgreSQL connection URL from environment variables.

    Uses: DATABASE_USERNAME, DATABASE_PASSWORD (optional; empty allowed),
    DATABASE_HOST, DATABASE_PORT, DATABASE_NAME.

    Returns:
        PostgreSQL URL (postgresql+psycopg2://...).

    Raises:
        ValueError: If any required env var is missing.
    """
    username = os.getenv("DATABASE_USERNAME")
    password = (
        os.getenv("DATABASE_PASSWORD") or ""
    )  # empty allowed (e.g. local trust auth)
    host = os.getenv("DATABASE_HOST")
    port = os.getenv("DATABASE_PORT", "5432")
    database = os.getenv("DATABASE_NAME")

    missing = []
    if not username:
        missing.append("DATABASE_USERNAME")
    if not host:
        missing.append("DATABASE_HOST")
    if not database:
        missing.append("DATABASE_NAME")

    if missing:
        raise ValueError(
            f"Missing required database environment variables: {', '.join(missing)}"
        )

    return f"postgresql+psycopg2://{username}:{password}@{host}:{port}/{database}"


def get_async_database_url() -> str:
    """Build PostgreSQL async connection URL (asyncpg) from environment variables.

    Uses the same env vars as get_database_url(): DATABASE_USERNAME,
    DATABASE_PASSWORD, DATABASE_HOST, DATABASE_PORT, DATABASE_NAME.

    Returns:
        PostgreSQL URL (postgresql+asyncpg://...).
    """
    username = os.getenv("DATABASE_USERNAME")
    password = os.getenv("DATABASE_PASSWORD") or ""
    host = os.getenv("DATABASE_HOST")
    port = os.getenv("DATABASE_PORT", "5432")
    database = os.getenv("DATABASE_NAME")

    missing = []
    if not username:
        missing.append("DATABASE_USERNAME")
    if not host:
        missing.append("DATABASE_HOST")
    if not database:
        missing.append("DATABASE_NAME")

    if missing:
        raise ValueError(
            f"Missing required database environment variables: {', '.join(missing)}"
        )

    return f"postgresql+asyncpg://{username}:{password}@{host}:{port}/{database}"


def create_sync_engine(echo: bool | None = None):
    """Create synchronous SQLAlchemy engine with tenant-specific schema support.

    Reads DATABASE_SCHEMA from environment and sets PostgreSQL search_path
    so all queries automatically use the tenant's schema.

    Args:
        echo: Log SQL statements. If None, uses SQL_ECHO env (default False).

    Returns:
        SQLAlchemy Engine for PostgreSQL with schema configured.
    """
    if echo is None:
        echo = os.getenv("SQL_ECHO", "false").lower() == "true"

    url = get_database_url()

    # Set search_path for tenant-specific schema via connect_args
    database_schema = os.getenv("DATABASE_SCHEMA")
    connect_args = {}

    if database_schema:
        # Set search_path in connection options - more reliable than event listener
        connect_args["options"] = f"-c search_path={database_schema},public"
        print(f"✓ Database schema configured: {database_schema}")
    else:
        print("⚠️  DATABASE_SCHEMA not set, using default 'public' schema")

    # Pool sizing is env-configurable with small, safe defaults so the total
    # connection count stays well under the RDS ceiling (see DB_POOL_* env vars).
    pool_size = int(os.getenv("DB_POOL_SIZE", "5"))
    max_overflow = int(os.getenv("DB_MAX_OVERFLOW", "10"))
    pool_timeout = int(os.getenv("DB_POOL_TIMEOUT", "10"))

    engine = create_engine(
        url,
        echo=echo,
        pool_pre_ping=True,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=pool_timeout,
        pool_recycle=3600,
        connect_args=connect_args,
    )

    return engine


try:
    sync_engine = create_sync_engine()
except ValueError:
    sync_engine = None  # type: ignore[assignment]

SyncSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=sync_engine,
)


def create_async_engine_instance(echo: bool | None = None):
    """Create asynchronous SQLAlchemy engine (asyncpg).

    Args:
        echo: Log SQL statements. If None, uses SQL_ECHO env (default False).

    Returns:
        SQLAlchemy AsyncEngine for PostgreSQL.
    """
    if echo is None:
        echo = os.getenv("SQL_ECHO", "false").lower() == "true"
    url = get_async_database_url()

    database_schema = os.getenv("DATABASE_SCHEMA")
    connect_args = {}
    if database_schema:
        # asyncpg uses server_settings to set search_path (equivalent of psycopg2 options)
        connect_args["server_settings"] = {"search_path": f"{database_schema},public"}

    return create_async_engine(
        url,
        echo=echo,
        pool_pre_ping=True,
        # NullPool: these engines are thread-local (one per SQS processor thread,
        # multiplied across pods); pooling here holds idle connections that
        # exhaust RDS. With NullPool a connection exists only during a query.
        poolclass=NullPool,
        pool_recycle=3600,
        connect_args=connect_args,
    )


_async_local = threading.local()


def _get_thread_async_engine():
    """Return the async engine for the current thread, creating one if needed."""
    if not hasattr(_async_local, "engine"):
        _async_local.engine = create_async_engine_instance()
    return _async_local.engine


def _get_thread_async_session_factory():
    """Return the async sessionmaker for the current thread."""
    if not hasattr(_async_local, "session_factory"):
        _async_local.session_factory = async_sessionmaker(
            _get_thread_async_engine(),
            class_=AsyncSession,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
    return _async_local.session_factory


class _ThreadLocalAsyncSessionFactory:
    """Callable proxy so ``AsyncSessionLocal()`` returns a session bound to
    a per-thread async engine.  Drop-in replacement for a plain
    ``async_sessionmaker`` instance.
    """

    def __call__(self):
        return _get_thread_async_session_factory()()


AsyncSessionLocal = _ThreadLocalAsyncSessionFactory()


def get_async_engine():
    """Return the per-thread async engine (e.g. for shutdown disposal)."""
    return _get_thread_async_engine()


async def get_async_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields an async database session.

    Commits on success, rolls back on exception, and always closes the session.

    Usage:
        @router.get("/users")
        async def list_users(db: AsyncSession = Depends(get_async_db)):
            result = await db.execute(select(User))
            return result.scalars().all()
    """
    async with AsyncSessionLocal() as db:
        try:
            yield db
            await db.commit()
        except Exception:
            await db.rollback()
            raise


def get_sync_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a sync database session.

    Commits on success, rolls back on exception, and always closes the session.

    Usage:
        @router.get("/users")
        def list_users(db: Session = Depends(get_sync_db)):
            return db.query(User).all()
    """
    db = SyncSessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_database_connection(
    max_retries: int = 5,
    retry_delay: int = 2,
) -> bool:
    """Verify database connectivity with retries.

    Intended for startup (e.g. FastAPI lifespan). Runs a simple SELECT 1.

    Args:
        max_retries: Number of attempts.
        retry_delay: Seconds between attempts.

    Returns:
        True if a attempt succeeds.

    Raises:
        Exception: If all attempts fail (with last error message).
    """
    for attempt in range(1, max_retries + 1):
        try:
            with sync_engine.connect() as conn:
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
    return False
