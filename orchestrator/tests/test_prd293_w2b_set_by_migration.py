"""prd293_w2b_set_by_20261205: a channel's last Test, and who set a workspace's secret and when (PRD-293
US-209, US-210).

* The revision chains onto ``prd293_w1_spend_limit_20261205``, its only child.
* ``channel_connections`` gains ``set_at``, ``set_by``, ``last_test_at`` and ``last_test_ok``;
  ``user_api_keys`` gains ``set_at`` and ``set_by``: all nullable, with ``ADD COLUMN IF NOT EXISTS``, as the
  models declare them, and no back-fill. The upgrade bounds its wait for a lock and sets it back as its last
  statement; the downgrade drops only those six columns, with ``IF EXISTS``.
* A channel's ``status`` and ``mode`` default to the plain words, in the model and after the upgrade; a row
  that held a quoted default holds the plain word after it.
* On Postgres, inside a transaction rolled back at the end: the columns ``create_all`` built are kept, a second
  run changes nothing, and the downgrade then the upgrade puts them back.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

import core.models  # noqa: F401  (registers every table on Base)
from core.models.channels import ChannelConnection
from core.models.core import UserApiKey

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd293_w2b_set_by_20261205", "prd293_w1_spend_limit_20261205"
MIGRATION = VERSIONS / f"{REVISION}.py"
SET_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
ADDED = {
    "channel_connections": (("set_at", "TIMESTAMP WITH TIME ZONE"), ("set_by", "INTEGER"),
                            ("last_test_at", "TIMESTAMP WITH TIME ZONE"), ("last_test_ok", "BOOLEAN")),
    "user_api_keys": (("set_at", "TIMESTAMP WITH TIME ZONE"), ("set_by", "INTEGER")),
}
MODELS = {"channel_connections": ChannelConnection, "user_api_keys": UserApiKey}
PLAIN_DEFAULTS = (
    "ALTER TABLE channel_connections ALTER COLUMN status SET DEFAULT 'inactive';",
    "ALTER TABLE channel_connections ALTER COLUMN mode SET DEFAULT 'webhook';",
    "UPDATE channel_connections SET status = 'inactive' WHERE status = '''inactive''';",
    "UPDATE channel_connections SET mode = 'webhook' WHERE mode = '''webhook''';",
)


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str) -> list:
    """What ``step`` sends, through an ``op`` with no connection, as in offline mode."""
    module = _module()
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append)
    getattr(module, step)()
    return statements


def _parents(down) -> list:
    return list(down) if isinstance(down, (list, tuple)) else [down] if down else []


def _revisions() -> dict:
    revisions = {}
    for path in VERSIONS.glob("*.py"):
        values = {}
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ("revision", "down_revision"):
                    values[node.targets[0].id] = ast.literal_eval(node.value)
        if isinstance(values.get("revision"), str):
            revisions[values["revision"]] = values.get("down_revision")
    return revisions


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_the_spend_limit_revision_as_its_only_child():
    module = _module()
    assert (module.revision, module.down_revision) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_bounds_its_wait_and_adds_the_six_columns_if_missing_with_no_back_fill():
    assert _statements("upgrade") == [
        SET_TIMEOUT,
        "ALTER TABLE channel_connections ADD COLUMN IF NOT EXISTS set_at TIMESTAMP WITH TIME ZONE;",
        "ALTER TABLE channel_connections ADD COLUMN IF NOT EXISTS set_by INTEGER;",
        "ALTER TABLE channel_connections ADD COLUMN IF NOT EXISTS last_test_at TIMESTAMP WITH TIME ZONE;",
        "ALTER TABLE channel_connections ADD COLUMN IF NOT EXISTS last_test_ok BOOLEAN;",
        "ALTER TABLE user_api_keys ADD COLUMN IF NOT EXISTS set_at TIMESTAMP WITH TIME ZONE;",
        "ALTER TABLE user_api_keys ADD COLUMN IF NOT EXISTS set_by INTEGER;",
        *PLAIN_DEFAULTS,
        DEFAULT_TIMEOUT,
    ]


def test_the_model_defaults_a_channels_status_and_mode_to_the_plain_words():
    table = ChannelConnection.__table__
    ddl = str(CreateTable(table).compile(dialect=postgresql.dialect()))
    assert "DEFAULT 'inactive'" in ddl and "DEFAULT 'webhook'" in ddl
    assert "'''" not in ddl


def test_the_downgrade_drops_only_the_six_columns():
    assert _statements("downgrade") == [
        "ALTER TABLE channel_connections DROP COLUMN IF EXISTS set_at;",
        "ALTER TABLE channel_connections DROP COLUMN IF EXISTS set_by;",
        "ALTER TABLE channel_connections DROP COLUMN IF EXISTS last_test_at;",
        "ALTER TABLE channel_connections DROP COLUMN IF EXISTS last_test_ok;",
        "ALTER TABLE user_api_keys DROP COLUMN IF EXISTS set_at;",
        "ALTER TABLE user_api_keys DROP COLUMN IF EXISTS set_by;",
    ]


@pytest.mark.parametrize("table", sorted(ADDED))
def test_the_model_declares_what_the_upgrade_adds_all_nullable(table):
    model_table = MODELS[table].__table__
    ddl = str(CreateTable(model_table).compile(dialect=postgresql.dialect()))
    for column, kind in ADDED[table]:
        assert f"{column} {kind}" in ddl
        assert model_table.c[column].nullable


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter, ``%`` is doubled."""
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def pg(db_session):
    """The tables ``create_all`` built; rolled back with ``db_session``."""
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    return SimpleNamespace(db=db_session)


def _run(db, step: str) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)))
    getattr(module, step)()


def _columns(db, table: str) -> set:
    return set(db.execute(text("SELECT column_name FROM information_schema.columns "
                               "WHERE table_schema = 'public' AND table_name = :t"), {"t": table}).scalars())


def _added(table: str) -> set:
    return {column for column, _kind in ADDED[table]}


@pytest.mark.parametrize("table", sorted(ADDED))
def test_on_a_create_all_database_the_upgrade_keeps_the_columns_and_a_second_run_changes_nothing(pg, table):
    assert _added(table) <= _columns(pg.db, table), "create_all built them"
    before = _columns(pg.db, table)

    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade")

    assert _columns(pg.db, table) == before


def _column_default(db, column: str) -> str:
    return db.execute(text("SELECT column_default FROM information_schema.columns WHERE table_schema = 'public' "
                           "AND table_name = 'channel_connections' AND column_name = :c"), {"c": column}).scalar()


def test_the_upgrade_puts_the_plain_word_in_a_row_and_a_default_that_held_the_quotes(pg):
    pg.db.execute(text("ALTER TABLE channel_connections ALTER COLUMN mode SET DEFAULT '''webhook'''"))
    pg.db.execute(text("ALTER TABLE channel_connections ALTER COLUMN status SET DEFAULT '''inactive'''"))
    row = str(uuid.uuid4())
    pg.db.execute(text("INSERT INTO channel_connections (id, workspace_id, platform) VALUES (:id, :ws, 'telegram')"),
                  {"id": row, "ws": str(uuid.uuid4())})

    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade")

    stored = pg.db.execute(text("SELECT status, mode FROM channel_connections WHERE id = :id"), {"id": row}).one()
    assert tuple(stored) == ("inactive", "webhook")
    assert _column_default(pg.db, "status").startswith("'inactive'")
    assert _column_default(pg.db, "mode").startswith("'webhook'")


def test_after_the_upgrade_lock_timeout_is_back_to_its_default(pg):
    _run(pg.db, "upgrade")
    setting, default = pg.db.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    assert setting == default


def test_the_downgrade_drops_the_columns_and_the_upgrade_adds_them_again(pg):
    _run(pg.db, "downgrade")
    for table in ADDED:
        assert not _added(table) & _columns(pg.db, table)

    _run(pg.db, "upgrade")
    for table in ADDED:
        assert _added(table) <= _columns(pg.db, table)
