"""Declarative bases for every Harness table; schema changes go through migrations.

Both bases share one metadata and one registry, so migrations see every table
and ``relationship()`` targets resolve by class name across model files.
"""

import re
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import UUID, DateTime, func
from sqlalchemy.orm import DeclarativeBase, Mapped, declared_attr, mapped_column


class Base(DeclarativeBase):
    """Base for tables keyed by a UUID ``id``.

    Provides:
    - UUID primary keys
    - Automatic timestamps (created_at, updated_at)
    - Auto-generated table names from class name
    - dict() method for serialization
    """

    # Primary key as UUID (PostgreSQL native UUID type)
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )

    # Automatic timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    @declared_attr.directive
    def __tablename__(cls) -> str:
        """Generate table name from class name (snake_case).

        Examples:
            User -> user
            UserProfile -> user_profile
            APIKey -> api_key
        """
        # Convert CamelCase to snake_case
        name = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", cls.__name__)
        return re.sub("([a-z0-9])([A-Z])", r"\1_\2", name).lower()

    def dict(self) -> dict[str, Any]:
        """Convert model instance to dictionary.

        Returns:
            Dictionary with all column values
        """
        return {
            column.name: getattr(self, column.name) for column in self.__table__.columns
        }

    def __repr__(self) -> str:
        """String representation of the model."""
        return f"<{self.__class__.__name__}(id={self.id})>"


class BusinessKeyBase(DeclarativeBase):
    """Base for models that use business keys as primary key (no UUID id).

    Shares metadata and registry with Base so Alembic, FKs, and relationship()
    name resolution work. Session and Run use this. Provides created_at and
    updated_at (no id).
    """

    metadata = Base.metadata
    registry = Base.registry

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    def dict(self) -> dict[str, Any]:
        """Convert model instance to dictionary."""
        return {
            column.name: getattr(self, column.name) for column in self.__table__.columns
        }

    def __repr__(self) -> str:
        """String representation (subclasses may override for better keys)."""
        return f"<{self.__class__.__name__}>"
