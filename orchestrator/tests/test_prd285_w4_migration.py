"""PRD-285 Wave 4 (US-402, §5.12): prd285_w4_models_per_workspace_20261202, the story's one migration.

* The revision chains onto ``prd286_w2_added_to_disconnected_20261201`` and is the one head; both head
  pins name it (``test_prd209_alembic_single_head.py``'s ``EXPECTED_HEAD``, ``test_prd236_w1_routes.py``'s
  chain).
* Its upgrade drops ``uq_llm_models_provider_model`` if it exists and adds it back, under the same name,
  unique on (``serving_provider``, ``model_id``, ``workspace_id``) ``NULLS NOT DISTINCT``: what the model
  declares, so a database ``create_all`` built is already there. It writes no row.
* Its downgrade puts the two-column rule back, and refuses with the count, changing nothing, while two
  rows share a provider and a name: it never deletes or renames a row.
* On Postgres, inside a transaction rolled back at the end: the upgrade twice over ``create_all``'s table
  keeps the rule; the rule allows one name in two workspaces and the install's list, and refuses a second
  install row or a second row in one workspace; the upserts that name the constraint still conflict with
  the install's row; the downgrade refuses while a name is shared, then succeeds once it is not.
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
from core.models.core import LLMModel

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd285_w4_models_per_workspace_20261202", "prd286_w2_added_to_disconnected_20261201"
MIGRATION = VERSIONS / f"{REVISION}.py"
RULE = "uq_llm_models_provider_model"
NEW_RULE = "UNIQUE NULLS NOT DISTINCT (serving_provider, model_id, workspace_id)"
OLD_RULE = "UNIQUE (serving_provider, model_id)"
ROW_WRITES = re.compile(r"\b(DELETE FROM|TRUNCATE|UPDATE \w+ SET|INSERT INTO|RENAME)\b", re.IGNORECASE)
OWN = "own_server"


def _assigned() -> dict:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Bind:
    """A connection whose one query answers ``shared``: (names held by more than one row, those rows)."""

    def __init__(self, shared):
        self.shared, self.asked = shared, []

    def execute(self, statement):
        self.asked.append(str(statement))
        return SimpleNamespace(one=lambda: self.shared)


def _statements(step: str, shared=(0, 0)) -> list:
    module = _module()
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append, get_bind=lambda: _Bind(shared))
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


def test_the_revision_chains_onto_prd286_w2_and_is_the_one_head():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert heads == {REVISION}
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert f'EXPECTED_HEAD = "{REVISION}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_drops_the_rule_if_it_exists_and_adds_it_per_workspace_writing_no_row():
    assert _statements("upgrade") == [
        f"ALTER TABLE llm_models DROP CONSTRAINT IF EXISTS {RULE};",
        f"ALTER TABLE llm_models ADD CONSTRAINT {RULE} {NEW_RULE};",
    ]
    assert not [s for s in _statements("upgrade") if ROW_WRITES.search(s)]


def test_the_model_declares_what_the_upgrade_adds():
    ddl = str(CreateTable(LLMModel.__table__).compile(dialect=postgresql.dialect()))
    assert f"CONSTRAINT {RULE} {NEW_RULE}" in ddl


def test_the_downgrade_takes_the_lock_checks_then_puts_the_two_column_rule_back():
    assert _statements("downgrade") == [
        "LOCK TABLE llm_models IN ACCESS EXCLUSIVE MODE;",
        f"ALTER TABLE llm_models DROP CONSTRAINT IF EXISTS {RULE};",
        f"ALTER TABLE llm_models ADD CONSTRAINT {RULE} {OLD_RULE};",
    ]
    assert not [s for s in _statements("downgrade") if ROW_WRITES.search(s)]


def test_the_downgrade_refuses_with_the_count_while_a_name_is_shared_and_changes_nothing():
    module = _module()
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append, get_bind=lambda: _Bind((2, 5)))

    with pytest.raises(RuntimeError) as refused:
        module.downgrade()

    message = str(refused.value)
    assert "2 model name(s)" in message and "5 rows" in message
    assert "Remove the extra rows first" in message and "Nothing was changed" in message
    assert statements == ["LOCK TABLE llm_models IN ACCESS EXCLUSIVE MODE;"]


# --------------------------------------------------------------------------- Postgres (CI)


@pytest.fixture
def pg(db_session, seed_workspace):
    """The table ``create_all`` built, two workspaces; rolled back with ``db_session``."""
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    return SimpleNamespace(db=db_session, first=seed_workspace(), second=seed_workspace(),
                           name=f"prd285-w4-{uuid.uuid4().hex[:10]}")


def _run(db, step: str) -> None:
    module = _module()
    module.op = SimpleNamespace(execute=lambda sql: db.execute(text(sql)), get_bind=db.connection)
    getattr(module, step)()


def _rule(db) -> str:
    return db.execute(text("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = :name"),
                      {"name": RULE}).scalar_one()


def _row(db, model_id: str, workspace_id=None, provider: str = OWN) -> None:
    db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status, workspace_id) VALUES (:p, :p, :m, :m, 32768, 4096, 'active', CAST(:ws AS uuid))"),
        {"p": provider, "m": model_id, "ws": workspace_id})


def _count(db, model_id: str) -> int:
    return db.execute(text("SELECT count(*) FROM llm_models WHERE model_id = :m"), {"m": model_id}).scalar_one()


def _shared_names(db) -> int:
    return db.execute(text("SELECT count(*) FROM (SELECT 1 FROM llm_models GROUP BY serving_provider, model_id "
                           "HAVING count(*) > 1) AS shared")).scalar_one()


def test_over_create_all_the_upgrade_twice_keeps_the_rule_and_every_row(pg):
    rows = pg.db.execute(text("SELECT count(*) FROM llm_models")).scalar_one()
    assert _rule(pg.db) == NEW_RULE

    _run(pg.db, "upgrade")
    _run(pg.db, "upgrade")

    assert _rule(pg.db) == NEW_RULE
    assert pg.db.execute(text("SELECT count(*) FROM llm_models")).scalar_one() == rows


def test_one_name_in_two_workspaces_and_the_installs_list_and_no_second_row_in_either(pg):
    from sqlalchemy.exc import IntegrityError

    for workspace_id in (pg.first, pg.second, None):
        _row(pg.db, pg.name, workspace_id)
    assert _count(pg.db, pg.name) == 3

    for workspace_id in (None, pg.first):  # NULLS NOT DISTINCT: a second install row clashes too
        with pytest.raises(IntegrityError, match=RULE):
            with pg.db.begin_nested():
                _row(pg.db, pg.name, workspace_id)
    assert _count(pg.db, pg.name) == 3


def test_the_upserts_that_name_the_constraint_still_conflict_with_the_installs_row(pg):
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    model_id = f"{pg.name}-route"
    seeded = ("INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
              "max_output_tokens) VALUES ('openai', 'openai', :m, :m, 128000, 4096) "
              f"ON CONFLICT ON CONSTRAINT {RULE} DO NOTHING")
    pg.db.execute(text(seeded), {"m": model_id})
    pg.db.execute(text(seeded), {"m": model_id})  # core/seeds/seed_models.py's shape
    synced = {"provider": "openai", "serving_provider": "openai", "model_id": model_id, "context_window": 1,
              "max_output_tokens": 1}
    for name in ("first sync", "second sync"):  # core/services/provider_catalog_sync.py's shape
        pg.db.execute(pg_insert(LLMModel.__table__).values(**synced, display_name=name)
                      .on_conflict_do_update(constraint=RULE, set_={"display_name": name}))

    assert _count(pg.db, model_id) == 1
    assert pg.db.execute(text("SELECT display_name FROM llm_models WHERE model_id = :m"),
                         {"m": model_id}).scalar_one() == "second sync"


def test_the_downgrade_refuses_while_a_name_is_shared_then_puts_the_rule_back(pg):
    assert _shared_names(pg.db) == 0, "the test database already holds a name on two rows of one provider"
    _row(pg.db, pg.name, pg.first)
    _row(pg.db, pg.name, None)

    with pytest.raises(RuntimeError, match=r"1 model name\(s\).*2 rows"):
        _run(pg.db, "downgrade")
    assert _rule(pg.db) == NEW_RULE and _count(pg.db, pg.name) == 2  # nothing changed, nothing deleted

    pg.db.execute(text("DELETE FROM llm_models WHERE model_id = :m AND workspace_id IS NOT NULL"), {"m": pg.name})
    _run(pg.db, "downgrade")
    assert _rule(pg.db) == OLD_RULE
    _run(pg.db, "upgrade")
    assert _rule(pg.db) == NEW_RULE
