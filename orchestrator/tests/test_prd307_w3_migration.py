"""PRD-307 Wave 3: the migration's three tables are the models' tables, with the indexes the rules stand on; it runs
over a database the models built, and it writes no row."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import inspect, text

from core.models import workspace_prompts

MIGRATION = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "prd307_w3_workspace_prompts_20261223.py"
MODELS = (workspace_prompts.WorkspacePromptVersion, workspace_prompts.WorkspacePromptTestCase,
          workspace_prompts.WorkspacePromptTestRun)
TABLES = {model.__tablename__ for model in MODELS}
SCHEMA = "prd307_w3_migration"


def _statements(direction: str) -> list:
    spec = importlib.util.spec_from_file_location(MIGRATION.stem, MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sent: list = []
    module.op = SimpleNamespace(execute=sent.append)
    getattr(module, direction)()
    return sent


def test_it_creates_and_drops_the_three_tables_and_writes_no_row():
    up, down = " ".join(_statements("upgrade")), " ".join(_statements("downgrade"))
    assert set(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", up)) == TABLES
    assert set(re.findall(r"DROP TABLE IF EXISTS (\w+)", down)) == TABLES
    assert not re.search(r"\b(INSERT|UPDATE|DELETE FROM)\b", up)


@pytest.fixture
def built(test_engine):
    """The migration's own tables, in a schema of their own that the test rolls back."""
    connection = test_engine.connect()
    transaction = connection.begin()
    connection.execute(text(f"CREATE SCHEMA {SCHEMA}"))
    connection.execute(text(f"SET LOCAL search_path TO {SCHEMA}, public"))
    yield connection
    transaction.rollback()
    connection.close()


def _in_the_schema(statement: str) -> str:
    named = re.sub(r"(CREATE TABLE )IF NOT EXISTS (\w+)", rf"\1{SCHEMA}.\2", statement)
    return re.sub(rf"\b(ON|REFERENCES) ({'|'.join(TABLES)})\b", rf"\1 {SCHEMA}.\2", named)


def _shape(indexes: list) -> set:
    return {(index["name"], tuple(index["column_names"]), bool(index["unique"])) for index in indexes}


def test_its_columns_keys_and_indexes_are_the_models(built, test_engine):
    for statement in _statements("upgrade"):
        built.execute(text(_in_the_schema(statement)))
    made, models = inspect(built), inspect(test_engine)
    for model in MODELS:
        table = model.__table__
        columns = {column["name"]: column["nullable"] for column in made.get_columns(table.name, schema=SCHEMA)}
        assert columns == {column.name: bool(column.nullable) for column in table.columns}, table.name
        assert made.get_pk_constraint(table.name, schema=SCHEMA)["constrained_columns"] == ["id"], table.name
        assert _shape(made.get_indexes(table.name, schema=SCHEMA)) == _shape(models.get_indexes(table.name)), table.name


def test_it_runs_over_the_tables_the_models_built(db_session):
    for statement in _statements("upgrade"):
        db_session.execute(text(statement))
    assert TABLES <= set(inspect(db_session.connection()).get_table_names())
