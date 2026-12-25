"""The frequent reads of board_tasks, orchestration_runs, llm_usage and heartbeat_results use their index.

Postgres uses a partial index only when the query's own words prove the index's condition. So each reader runs
against empty temporary copies of the tables that have the indexes of ``hot_reads_indexes_20261224`` and a ticket's
id, and no other. Postgres is then asked to plan exactly the statements the reader sent. Whole-table reads are made as
dear as they can be, so a plan that still has one means that no index can serve the statement: a reader's condition, or
an index's, moved.
"""
from __future__ import annotations

import importlib.util
import json
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import event, text

from api.analytics_real import get_primitive_health
from api.board_tasks import ticket_cost
from core.services.prompt_run_reads import run_cost
from services import board_dispatcher
from services.budgets import playbook_holds
from services.coordinator_db_steps import load_awaiting_approval_runs, load_pending_output_runs, load_planning_runs
from services.daily_spend_guard import release_spend_holds
from services.mission_cost import mission_tokens_from_ledger

MIGRATION = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "hot_reads_indexes_20261224.py"
TABLES = ("board_tasks", "orchestration_runs", "llm_usage", "heartbeat_results")
NOON = datetime(2026, 12, 24, 12, 0)


def _indexes():
    spec = importlib.util.spec_from_file_location("hot_reads_indexes_under_test", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.INDEXES


@pytest.fixture
def db(db_session):
    """``db_session`` over temporary copies of the tables (they hide the real ones), with the new indexes."""
    for table in TABLES:
        db_session.execute(text(f"CREATE TEMP TABLE {table} (LIKE public.{table} INCLUDING DEFAULTS)"))
    db_session.execute(text("CREATE UNIQUE INDEX board_tasks_by_id ON board_tasks (id)"))  # the claim updates by id
    for name, definition in _indexes():
        db_session.execute(text(f"CREATE INDEX {name} {definition}"))
    db_session.execute(text("SET LOCAL enable_seqscan = off"))
    db_session.execute(text("SET LOCAL enable_bitmapscan = off"))
    return db_session


@contextmanager
def _recorded(db):
    """Every statement sent on the session's connection meanwhile, with its parameters."""
    connection, sent = db.connection(), []

    def _record(_conn, _cursor, statement, parameters, _context, _many):
        sent.append((statement, parameters))

    event.listen(connection, "before_cursor_execute", _record)
    try:
        yield sent
    finally:
        event.remove(connection, "before_cursor_execute", _record)


def _plans(db, table: str, read) -> list:
    """Postgres's plan for each statement on ``table`` that ``read`` sends."""
    with _recorded(db) as sent:
        read()
    on_table = [(statement, parameters) for statement, parameters in sent if table in statement]
    assert on_table, f"nothing read {table}"
    return ["\n".join(db.connection().exec_driver_sql(f"EXPLAIN {statement}", parameters).scalars())
            for statement, parameters in on_table]


def _held_playbook_cards(db) -> None:
    db.execute(playbook_holds._HELD, {"key": playbook_holds.PLAYBOOK_SPEND_HOLD_KEY}).fetchall()


def _claim(db, slots) -> None:
    board_dispatcher.claim_tasks(db, worker_id="w", limit=5, lease_seconds=60, max_slots_per_agent=slots)


@pytest.mark.parametrize("index, table, read", [
    ("ix_board_tasks_live", "board_tasks",
     lambda db: board_dispatcher.requeue_expired_leases(db, max_attempts=2)),
    ("ix_board_tasks_live", "board_tasks", release_spend_holds),
    ("ix_board_tasks_live", "board_tasks", _held_playbook_cards),
    ("ix_board_tasks_live", "board_tasks", lambda db: _claim(db, 1)),
    ("ix_board_tasks_live", "board_tasks", lambda db: _claim(db, None)),
    ("ix_board_tasks_sla_due", "board_tasks", board_dispatcher.scan_sla_breaches),
    ("ix_orchestration_runs_state", "orchestration_runs", load_planning_runs),
    ("ix_orchestration_runs_state", "orchestration_runs", load_awaiting_approval_runs),
    ("ix_orchestration_runs_state", "orchestration_runs", load_pending_output_runs),
    ("ix_llm_usage_execution", "llm_usage", lambda db: ticket_cost(db, 1)),
    ("ix_llm_usage_execution", "llm_usage", lambda db: mission_tokens_from_ledger(db, uuid4())),
    ("ix_llm_usage_execution", "llm_usage", lambda db: run_cost(db, uuid4())),
], ids=["expired-leases", "spend-holds", "held-playbooks", "claim-with-slots", "claim", "late-tickets",
        "planning-runs", "runs-awaiting-approval", "runs-to-file", "ticket-cost", "mission-tokens", "test-run-cost"])
def test_the_read_goes_through_its_index_and_never_through_the_whole_table(db, index, table, read):
    for plan in _plans(db, table, lambda: read(db)):
        assert index in plan and f"Seq Scan on {table}" not in plan, plan


def test_the_newest_completed_runs_come_from_the_index_already_in_order(db):
    (plan,) = _plans(db, "orchestration_runs", lambda: load_pending_output_runs(db))
    assert "Sort" not in plan, plan


# --------------------------------------------------------------------------- the health tile


def _check(db, workspace_id, primitive: str, status: str, at: datetime, finding_type: str = "primitive_check") -> None:
    finding = {"finding_type": finding_type, "primitive": primitive, "status": status, "detail": ""}
    db.execute(text(
        "INSERT INTO heartbeat_results (id, source_type, source_id, workspace_id, status, findings, created_at) "
        "VALUES ((SELECT COALESCE(MAX(id), 0) + 1 FROM heartbeat_results), 'orchestrator', :ws, CAST(:ws AS uuid), "
        "'success', CAST(:findings AS jsonb), :at)"),
        {"ws": str(workspace_id), "findings": json.dumps([finding]), "at": at})


def _tile(db, workspace_id) -> dict:
    answer = get_primitive_health(ctx=SimpleNamespace(workspace_id=workspace_id), db=db)
    return {entry["name"]: (entry["status"], entry["last_checked"]) for entry in answer["primitives"]}


def test_the_health_tile_looks_each_latest_check_up_in_its_index(db):
    (plan,) = _plans(db, "heartbeat_results", lambda: _tile(db, uuid4()))
    assert "ix_heartbeat_results_primitive" in plan, plan
    assert "Limit" in plan and "Sort" not in plan and "Seq Scan on heartbeat_results" not in plan, plan


def test_the_health_tile_shows_each_latest_check_of_this_workspace_only(db):
    mine, other = uuid4(), uuid4()
    _check(db, mine, "chat", "down", NOON - timedelta(hours=2))
    _check(db, mine, "chat", "green", NOON)
    _check(db, mine, "chat", "degraded", NOON - timedelta(hours=1))
    _check(db, mine, "rag", "degraded", NOON - timedelta(days=30))
    _check(db, mine, "memory", "down", NOON, finding_type="agent_health")
    _check(db, other, "graph", "green", NOON)

    tile = _tile(db, mine)

    assert len(tile) == 8
    assert tile["chat"] == ("green", NOON.isoformat())
    assert tile["rag"] == ("degraded", (NOON - timedelta(days=30)).isoformat())
    assert {name for name, shown in tile.items() if shown == ("unknown", None)} == set(tile) - {"chat", "rag"}
