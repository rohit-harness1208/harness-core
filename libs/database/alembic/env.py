"""
Alembic migration environment.

Uses sync_base metadata and sync_session URL. Run from repo root or from
src/libs/database with: alembic revision --autogenerate -m "message"
"""

import os
import sys
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool, text

# env.py lives at <root>/libs/database/alembic/env.py in both layouts:
#   Local repo: src/libs/database/alembic/env.py  → 3 up = src/
#   Container:  /app/libs/database/alembic/env.py → 3 up = /app/
# Either way, "libs.database" resolves from that parent.
_here = os.path.dirname(os.path.abspath(__file__))
_packages_root = os.path.abspath(os.path.join(_here, "..", "..", ".."))
if _packages_root not in sys.path:
    sys.path.insert(0, _packages_root)

from libs.database.hcp_structured_models import (  # noqa: F401 - hcp schema tables
    HCP,
    HCPAffiliation,
    HCPAlignment,
    HCPFocusArea,
    HCPInteraction,
    HCPMedicalEvent,
    HCPMetric,
    HCPNBAAlert,
    HCPPublication,
    HCPSpecializationMap,
    PayerAccess,
    Product,
    Site,
    SiteMetric,
    Specialization,
)
from libs.database.sync_base import Base
from libs.database.sync_models import (  # noqa: F401 - for autogenerate
    Alert,
    DatasetRefreshLog,
    ExternalCrmMapping,
    Feedback,
    Notification,
    Persona,
    PersonaMapping,
    Role,
    Run,
    Session,
    Tenant,
    TenantSetting,
    User,
    UserPreference,
)
from libs.database.sync_session import get_database_url

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Use URL from env (DATABASE_*) so credentials stay out of alembic.ini
config.set_main_option("sqlalchemy.url", get_database_url())

target_metadata = Base.metadata

# Get tenant-specific schema from environment
database_schema = os.getenv("DATABASE_SCHEMA")
if database_schema:
    print(f"✓ Alembic using schema: {database_schema}")
else:
    print("⚠️  DATABASE_SCHEMA not set, migrations will use 'public' schema")


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (SQL emitted to script, no DB connection).

    Includes SET search_path in generated SQL if DATABASE_SCHEMA is configured.
    """
    url = config.get_main_option("sqlalchemy.url")

    # Add search_path to generated SQL if schema is configured
    context_config = {
        "url": url,
        "target_metadata": target_metadata,
        "literal_binds": True,
        "dialect_opts": {"paramstyle": "named"},
    }

    if database_schema:
        context_config["version_table_schema"] = database_schema

    context.configure(**context_config)

    with context.begin_transaction():
        # Emit SET search_path in offline SQL
        if database_schema:
            context.execute(text(f"SET search_path TO {database_schema}, public"))
        context.run_migrations()


def include_object(object, name, type_, reflected, compare_to):
    """Filter objects for autogenerate (e.g. exclude external tables)."""
    return True


def run_migrations_online() -> None:
    """Run migrations in 'online' mode (live DB connection).

    Sets search_path to tenant-specific schema if DATABASE_SCHEMA is configured.
    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        # Set search_path for tenant-specific schema
        if database_schema:
            connection.execute(text(f"SET search_path TO {database_schema}, public"))
            connection.commit()

        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
            include_object=include_object,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
