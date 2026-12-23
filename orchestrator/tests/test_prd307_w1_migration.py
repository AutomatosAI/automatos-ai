"""PRD-307 Wave 1: the migration's four tables are the models' tables, it can run over a database the models built,
and it gives no workspace a limit."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import inspect, text

from core.models import budgets

MIGRATION = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "prd307_w1_workspace_budgets_20261222.py"
MODELS = (budgets.WorkspaceBudget, budgets.WorkspaceBudgetSpend, budgets.BudgetReservation, budgets.BudgetAlertEvent)
TABLES = {model.__tablename__ for model in MODELS}


def _statements(direction: str) -> list:
    spec = importlib.util.spec_from_file_location(MIGRATION.stem, MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sent: list = []
    module.op = SimpleNamespace(execute=sent.append)
    getattr(module, direction)()
    return sent


def test_it_creates_and_drops_the_four_tables_and_writes_no_row():
    up, down = " ".join(_statements("upgrade")), " ".join(_statements("downgrade"))
    assert set(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", up)) == TABLES
    assert set(re.findall(r"DROP TABLE IF EXISTS (\w+)", down)) == TABLES
    assert not re.search(r"\b(INSERT|UPDATE|DELETE FROM)\b", up)


@pytest.fixture
def built(test_engine):
    """The migration's own tables, in a schema of their own that the test rolls back."""
    connection = test_engine.connect()
    transaction = connection.begin()
    connection.execute(text("CREATE SCHEMA prd307_migration"))
    connection.execute(text("SET LOCAL search_path TO prd307_migration, public"))
    yield connection
    transaction.rollback()
    connection.close()


def test_its_columns_and_keys_are_the_models(built):
    for statement in _statements("upgrade"):
        built.execute(text(statement.replace("CREATE TABLE IF NOT EXISTS ", "CREATE TABLE prd307_migration.")
                           .replace("ON budget_reservations", "ON prd307_migration.budget_reservations")))
    made = inspect(built)
    for model in MODELS:
        table = model.__table__
        columns = {column["name"]: column["nullable"] for column in
                   made.get_columns(table.name, schema="prd307_migration")}
        assert columns == {column.name: bool(column.nullable) for column in table.columns}, table.name
        key = made.get_pk_constraint(table.name, schema="prd307_migration")["constrained_columns"]
        assert set(key) == {column.name for column in table.primary_key}, table.name


def test_it_runs_over_the_tables_the_models_built(db_session):
    for statement in _statements("upgrade"):
        db_session.execute(text(statement))
    found = set(inspect(db_session.connection()).get_table_names())
    assert TABLES <= found
