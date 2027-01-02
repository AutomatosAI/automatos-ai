"""Workers that start together on a new database make its tables one at a time.

Each worker runs ``create_tables`` as it starts. ``create_all`` looks for a table and then makes it, so
two workers could both find one missing; the second then failed with "already exists" and skipped the rest
of its database stage. The tests use a throwaway schema and need a real Postgres.
"""
from __future__ import annotations

import ast
import threading
import uuid
from pathlib import Path

import pytest
from sqlalchemy import Column, Integer, MetaData, Table, create_engine, inspect, text
from sqlalchemy.exc import OperationalError

from core.database import database

_MAIN = Path(__file__).resolve().parents[1] / "main.py"
WORKERS = 4
WAIT_S = 10


@pytest.fixture
def new_database(monkeypatch):
    """``create_tables`` on an empty schema, with thirty tables to make and a lock id of its own."""
    url = database.get_database_url()
    schema = f"tables_in_turn_{uuid.uuid4().hex[:12]}"
    admin = create_engine(url)
    try:
        with admin.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"needs a reachable Postgres: {exc}")
    metadata = MetaData()
    for number in range(30):
        Table(f"made_{number}", metadata, Column("id", Integer, primary_key=True))
    engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"}, pool_size=WORKERS + 1)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "Base", type("Base", (), {"metadata": metadata}))
    monkeypatch.setattr(database, "TABLES_LOCK_ID", uuid.uuid4().int % 2**31)
    yield engine
    engine.dispose()
    with admin.begin() as conn:
        conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
    admin.dispose()


def _start(target) -> threading.Thread:
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


def test_workers_that_start_together_all_finish(new_database):
    together, errors = threading.Barrier(WORKERS), []

    def worker():
        together.wait(WAIT_S)
        try:
            database.create_tables()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    for thread in [_start(worker) for _ in range(WORKERS)]:
        thread.join(WAIT_S)
    assert errors == []
    assert len(inspect(new_database).get_table_names()) == 30


def test_a_worker_waits_only_while_tables_are_missing(new_database):
    with new_database.connect() as other:
        other.execute(text("SELECT pg_advisory_lock(:id)"), {"id": database.TABLES_LOCK_ID})
        waiting = _start(database.create_tables)
        waiting.join(0.5)
        assert waiting.is_alive(), "it made the tables while another worker had the turn"
        other.execute(text("SELECT pg_advisory_unlock(:id)"), {"id": database.TABLES_LOCK_ID})
        waiting.join(WAIT_S)
        assert not waiting.is_alive()

        other.execute(text("SELECT pg_advisory_lock(:id)"), {"id": database.TABLES_LOCK_ID})
        nothing_missing = _start(database.create_tables)
        nothing_missing.join(WAIT_S)
        assert not nothing_missing.is_alive(), "every later start would queue here"
        other.execute(text("SELECT pg_advisory_unlock_all()"))


def test_the_wait_has_a_limit_and_the_table_statements_keep_their_own(new_database, monkeypatch):
    with new_database.begin() as conn:
        conn.execute(text("SET LOCAL lock_timeout = '7s'"))
        database._wait_for_a_turn(conn)
        assert conn.execute(text("SHOW lock_timeout")).scalar() == "7s"
        monkeypatch.setattr(database, "TABLES_LOCK_WAIT", "50ms")
        with pytest.raises(OperationalError, match="lock timeout"):
            database.create_tables()


def test_the_models_are_set_up_before_the_edition_checks_lock():
    """SQLAlchemy sets up every model at a process's first query. Inside that lock the other workers waited for it."""
    tree = ast.parse(_MAIN.read_text(encoding="utf-8"))
    boot = next(node for node in tree.body if getattr(node, "name", "") == "_boot_phase_1_core")
    block = next(node for node in ast.walk(boot) if isinstance(node, ast.Try) and node.finalbody)
    assert [ast.unparse(step) for step in block.body] == ["configure_mappers()", "create_tables()"]
    assert "confirm_edition()" in ast.unparse(block.finalbody[0])
