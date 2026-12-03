"""PRD-287 Wave 4 (US-410, D30): prd287_w4_key_tried_at_20261203, the wave's one migration.

* The revision chains onto ``messages_chat_created_index_20261203`` (the messages chat index) and sits under the one head:
  ``prd288_w3_records_and_pages_20261203`` (``CHILD``) chains onto it, so it is an ancestor of the head (a revision
  chained on later moves only the head pins). Both head pins name it in their history
  (``test_prd209_alembic_single_head.py``, ``test_prd236_w1_routes.py``'s chain).
* ``user_api_keys`` gains ``check_tried_at`` (naive UTC, nullable) with ``ADD COLUMN IF NOT EXISTS``: what
  the model declares, so a database ``create_all`` built is already there. No row is written.
* The upgrade bounds its wait for a lock and sets it back to the default as its last statement. The
  downgrade drops only that column, with ``IF EXISTS``.
* On Postgres, inside a transaction rolled back at the end: the upgrade twice over ``create_all``'s table
  keeps the column and every row, and the downgrade then the upgrade again drops and adds only it.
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
from core.models.core import UserApiKey

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd287_w4_key_tried_at_20261203", "messages_chat_created_index_20261203"
CHILD = "prd288_w3_records_and_pages_20261203"  # PRD-288 Wave 3's revision, on this one
MIGRATION = VERSIONS / f"{REVISION}.py"
COLUMN = "check_tried_at"
SET_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
ROW_WRITES = re.compile(r"\b(DELETE FROM|TRUNCATE|DROP TABLE|RENAME|INSERT INTO|UPDATE)\b", re.IGNORECASE)
KEPT_COLUMNS = ("check_status", "checked_at", "check_message")  # PRD-287 Wave 1's, left alone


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


def _ancestors(revisions: dict, revision: str) -> set:
    seen, todo = set(), [revision]
    while todo:
        for parent in _parents(revisions.get(todo.pop())):
            if parent not in seen:
                seen.add(parent)
                todo.append(parent)
    return seen


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_the_messages_chat_index_and_sits_under_the_one_head():
    module = _module()
    assert (module.revision, module.down_revision) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    # PRD-288 Wave 3 chained its revision onto this one (tests/test_prd288_w3_migration.py pins it).
    assert [rev for rev, down in revisions.items() if REVISION in _parents(down)] == [CHILD]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert len(heads) == 1
    (head,) = heads
    assert head == REVISION or REVISION in _ancestors(revisions, head)
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{head}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_bounds_its_wait_and_adds_the_column_if_missing():
    assert _statements("upgrade") == [
        SET_TIMEOUT,
        f"ALTER TABLE user_api_keys ADD COLUMN IF NOT EXISTS {COLUMN} TIMESTAMP WITHOUT TIME ZONE;",
        DEFAULT_TIMEOUT,
    ]


def test_the_upgrade_writes_no_row_and_leaves_the_key_state_alone():
    statements = _statements("upgrade")
    assert not [s for s in statements if ROW_WRITES.search(s)]
    assert not [s for s in statements for column in KEPT_COLUMNS if column in s]


def test_the_downgrade_drops_only_the_column_it_added():
    assert _statements("downgrade") == [f"ALTER TABLE user_api_keys DROP COLUMN IF EXISTS {COLUMN};"]


def test_the_model_declares_what_the_upgrade_adds():
    ddl = str(CreateTable(UserApiKey.__table__).compile(dialect=postgresql.dialect()))
    assert f"{COLUMN} TIMESTAMP WITHOUT TIME ZONE," in ddl  # nullable, no default
    assert UserApiKey.__table__.c[COLUMN].nullable is True


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter, ``%`` is doubled."""
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def pg(db_session):
    """The table ``create_all`` built; rolled back with ``db_session``."""
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    return SimpleNamespace(db=db_session)


def _run(db, step: str) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)))
    getattr(module, step)()


def _columns(db) -> set:
    return set(db.execute(text("SELECT column_name FROM information_schema.columns "
                               "WHERE table_schema = 'public' AND table_name = 'user_api_keys'")).scalars())


def _key(db, seed_workspace) -> int:
    return db.execute(text(
        "INSERT INTO user_api_keys (workspace_id, provider, encrypted_key, is_active, check_status) "
        "VALUES (CAST(:ws AS uuid), 'openai', 'enc-1', true, 'works') RETURNING id"),
        {"ws": seed_workspace()}).scalar_one()


def test_over_create_all_the_upgrade_twice_keeps_the_column_and_every_row(pg):
    rows = pg.db.execute(text("SELECT count(*) FROM user_api_keys")).scalar_one()
    assert COLUMN in _columns(pg.db)  # create_all built it

    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade")

    assert COLUMN in _columns(pg.db)
    assert pg.db.execute(text("SELECT count(*) FROM user_api_keys")).scalar_one() == rows


def test_after_the_upgrade_lock_timeout_is_back_to_its_default(pg):
    _run(pg.db, "upgrade")
    setting, default = pg.db.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    assert setting == default


def test_the_downgrade_drops_only_the_column_and_the_upgrade_puts_it_back_never_tried(pg, seed_workspace):
    key_id = _key(pg.db, seed_workspace)

    _run(pg.db, "downgrade")
    assert COLUMN not in _columns(pg.db) and set(KEPT_COLUMNS) <= _columns(pg.db)

    _run(pg.db, "upgrade")
    tried, status = pg.db.execute(text(f"SELECT {COLUMN}, check_status FROM user_api_keys WHERE id = :id"),
                                  {"id": key_id}).one()
    assert (tried, status) == (None, "works")
