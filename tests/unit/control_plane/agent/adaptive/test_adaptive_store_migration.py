"""The Alembic migration of the store's tables: one head, runs on an empty
database (SQLite here; a fresh Postgres database when ``HARNESS_TEST_PG_URL`` is
set, through the real alembic command path) and matches the models exactly."""

import importlib.util
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import MetaData, create_engine, inspect, make_url, text
from store_support import PG_URL, TABLES
from trust_state_support import TRUST_TABLES

from control_plane.database.base import Base

ALEMBIC_INI = (
    Path(__file__).resolve().parents[5] / "src" / "libs" / "database" / "alembic.ini"
)
FIRST = "adaptive_tool_store_001"
REVISION = "adaptive_tool_store_002"
TRUST_REVISION = "adaptive_trust_state_001"
OBO_REVISION = "adaptive_obo_state_001"
OBO_TABLES = {"adaptive_obo_events", "adaptive_obo_streams"}
TABLE_NAMES = {t.name for t in [*TABLES, *TRUST_TABLES]} | OBO_TABLES


def script_directory():
    return ScriptDirectory.from_config(Config(str(ALEMBIC_INI)))


def load_revision(revision):
    path = next(Path(script_directory().versions).glob(f"{revision}_*.py"))
    spec = importlib.util.spec_from_file_location(f"adaptive_{revision}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class migration_module:  # noqa: N801 - both revisions, applied in order
    @staticmethod
    def upgrade():
        load_revision(FIRST).upgrade()
        load_revision(REVISION).upgrade()

    @staticmethod
    def downgrade():
        load_revision(REVISION).downgrade()
        load_revision(FIRST).downgrade()


def own_tables_only(object_, name, type_, reflected, compare_to):
    return type_ != "table" or name in TABLE_NAMES


def diff_with_models(connection):
    context = MigrationContext.configure(
        connection,
        opts={
            # SQLite reflects UUID as NUMERIC; types are compared on Postgres only.
            "compare_type": connection.dialect.name == "postgresql",
            "include_object": own_tables_only,
        },
    )
    only_ours = [t for t in Base.metadata.sorted_tables if t.name in TABLE_NAMES]
    metadata = MetaData()
    for table in only_ours:
        table.to_metadata(metadata)
    return compare_metadata(context, metadata)


def test_there_is_one_head_and_ours_sit_on_top_of_the_previous_one():
    scripts = script_directory()
    # exactly one head, a linear chain: store 001 -> store 002 (seal columns) -> trust state -> obo state
    assert scripts.get_heads() == [OBO_REVISION]
    assert scripts.get_revision(FIRST).down_revision == "wizard_hcp_cov_idx_001"
    assert scripts.get_revision(REVISION).down_revision == FIRST
    assert scripts.get_revision(TRUST_REVISION).down_revision == REVISION
    assert scripts.get_revision(OBO_REVISION).down_revision == TRUST_REVISION


def test_upgrade_and_downgrade_on_an_empty_sqlite_database(tmp_path):
    module = migration_module
    trust = load_revision(TRUST_REVISION)
    obo = load_revision(OBO_REVISION)
    engine = create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    with engine.begin() as connection:
        assert inspect(connection).get_table_names() == []
        context = MigrationContext.configure(connection)
        with Operations.context(context):
            module.upgrade()
            module.upgrade()  # guarded: a rerun changes nothing
            trust.upgrade()
            trust.upgrade()
            obo.upgrade()
            obo.upgrade()
        assert set(inspect(connection).get_table_names()) == TABLE_NAMES
        assert diff_with_models(connection) == []
        with Operations.context(context):
            obo.downgrade()
            trust.downgrade()
            module.downgrade()
        assert inspect(connection).get_table_names() == []


def alembic_cli(env, *args):
    """Run the real alembic command line in its own process (alembic's env.py
    reconfigures logging, which must not leak into other tests)."""
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", str(ALEMBIC_INI), *args],
        env=env,
        cwd=ALEMBIC_INI.parents[2],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not PG_URL, reason="HARNESS_TEST_PG_URL is not set")
def test_real_alembic_run_on_a_fresh_postgres_database():
    base = make_url(PG_URL)
    name = f"fresh_{uuid.uuid4().hex[:10]}"
    admin = create_engine(base, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    env = {
        **{k: v for k, v in os.environ.items() if k != "DATABASE_SCHEMA"},
        "DATABASE_HOST": base.host,
        "DATABASE_PORT": str(base.port or 5432),
        "DATABASE_NAME": name,
        "DATABASE_USERNAME": base.username,
        "DATABASE_PASSWORD": base.password or "",
    }
    try:
        # The older revisions do not replay on an empty database, so mark it as
        # being at our parent and run only ours: it needs nothing from them.
        alembic_cli(env, "stamp", "wizard_hcp_cov_idx_001")
        alembic_cli(env, "upgrade", "head")
        fresh = create_engine(base.set(database=name))
        with fresh.connect() as connection:
            assert TABLE_NAMES <= set(inspect(connection).get_table_names())
            assert diff_with_models(connection) == []
        alembic_cli(env, "downgrade", REVISION)  # drops the trust state tables
        alembic_cli(env, "downgrade", "-2")  # the seal columns, then the store tables
        with fresh.connect() as connection:
            assert not TABLE_NAMES & set(inspect(connection).get_table_names())
        fresh.dispose()
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        admin.dispose()
