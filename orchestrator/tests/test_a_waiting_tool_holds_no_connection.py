"""A tool that waits on something outside holds no database connection while it waits.

A connected app's answer, a ticket another agent is working on, a request to another server: each can
take seconds or minutes. The session had read before the wait (the checks, the ticket), and its open
transaction kept a pooled connection until the tool returned. A transaction that has only read is now
ended before the wait; one that wrote, or holds a lock, is kept as it was.

The sessions are real, on the test database. What is waited for is a stand-in that notes whether the
session was in a transaction at that moment.
"""
from __future__ import annotations

import asyncio
from inspect import unwrap
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from modules.nl2sql.service import DatabaseKnowledgeService
from modules.tools.execution import unified_executor
from modules.tools.execution.unified_executor import UnifiedToolExecutor

READ = "SELECT 1"
LOCK = "SELECT pg_advisory_xact_lock(7291)"  # a lock counts as a write
WS = uuid4()

only_read_or_wrote = pytest.mark.parametrize("before, held", [(READ, False), (LOCK, True)], ids=["read", "wrote"])


@pytest.fixture
def engine(test_db_url):
    made = create_engine(test_db_url)
    yield made
    made.dispose()


# ── a connected app ─────────────────────────────────────────────────────────


@only_read_or_wrote
def test_a_connected_apps_answer_is_waited_for(engine, monkeypatch, before, held):
    import core.composio.gate as gate
    import core.composio.tool_executor as tool_executor

    monkeypatch.setattr(gate, "composio_disabled_reason", lambda: None)
    monkeypatch.setattr(tool_executor, "composio_action_denial_async", AsyncMock(return_value=None))
    monkeypatch.setattr(tool_executor, "post_action_refusal", AsyncMock(return_value=None))
    seen = []
    with Session(engine) as db:
        def answer(**_call):
            seen.append(db.in_transaction())
            return {"success": True, "data": None, "error": None}

        def entity(_workspace_id):
            db.execute(text(before))  # the last thing read before the wait
            return {"composio_entity_id": "entity-1"}

        executor = tool_executor.ComposioToolExecutor(db, client=NS(execute_action=answer))
        monkeypatch.setattr(executor, "get_entity_for_workspace", entity)
        result = asyncio.run(executor.execute("GITHUB_LIST_REPOS", {}, agent_id=1, workspace_id=WS,
                                              app_name="GITHUB", skip_validation=True))
        db.rollback()

    assert result["success"] is True, result
    assert seen == [held]


# ── a ticket ────────────────────────────────────────────────────────────────


class _TicketSession(Session):
    """A real session. Each lookup reads on its connection and answers with a stand-in ticket."""

    def __init__(self, engine, statuses):
        super().__init__(engine)
        self._statuses = list(statuses)

    def query(self, *_entities, **_kwargs):
        self.execute(text(READ))
        return NS(filter=lambda *_criteria: NS(first=self._ticket), get=lambda _id: NS(name="Bob"))

    def _ticket(self):
        return NS(id=92, workspace_seq=42, source_type="user", title="Write the page", status=self._statuses.pop(0),
                  assigned_agent_id=15, started_at=None, completed_at=None, runtime_ref=None)


@only_read_or_wrote
def test_a_ticket_is_waited_for(engine, monkeypatch, before, held):
    from modules.tools.discovery.handlers_board_tasks import wait_for_board_task

    seen = []
    with _TicketSession(engine, ["in_progress", "in_progress", "done"]) as db:
        async def sleep(_seconds):
            seen.append(db.in_transaction())

        db.execute(text(before))
        monkeypatch.setattr(asyncio, "sleep", sleep)
        result = asyncio.run(unwrap(wait_for_board_task)(db, WS, {"task_id": 92}))
        db.rollback()

    assert result["terminal"] is True and result["status"] == "done", result
    assert seen == [held, held]


# ── every other tool ────────────────────────────────────────────────────────


@pytest.fixture
def no_records(monkeypatch):
    """The rows written about a call, on threads of their own, are not what is tested here."""
    for name in ("fire_telemetry", "capture_tool_outcome", "fire_tool_trace"):
        monkeypatch.setattr(unified_executor, name, lambda **_kwargs: None)


def _executor(db, monkeypatch, before=READ):
    """An executor whose policy check reads (or locks) on ``db`` and lets the call through."""
    def let_through(_self, *_args, **_kwargs):
        db.execute(text(before))

    monkeypatch.setattr(UnifiedToolExecutor, "_policy_gate_check", let_through)
    executor = UnifiedToolExecutor.__new__(UnifiedToolExecutor)
    executor.db, executor.composio_actions = db, {}
    executor._tool_registry = NS(get_tool=lambda _name: NS(metadata=None))
    return executor


@only_read_or_wrote
def test_a_tool_runs_after_the_reads_of_its_checks_have_ended(engine, monkeypatch, no_records, before, held):
    seen = []
    with Session(engine) as db:
        async def http_request(*_args, **_kwargs):
            seen.append(db.in_transaction())
            return {"success": True}

        executor = _executor(db, monkeypatch, before)
        executor.tool_routes = {"http_request": http_request}
        result = asyncio.run(executor.execute_tool("http_request", {"url": "https://example.com"}, agent_id=1))
        db.rollback()

    assert result == {"success": True}
    assert seen == [held]


class _Questions(DatabaseKnowledgeService):
    """The real service, with its lookup and its query faked. It notes whose session it was given, and
    whether the caller was in a transaction while the query ran."""

    def __init__(self, caller):
        self.caller, self.given, self.during = caller, [], []

    async def active_sources(self, workspace_id, db_session=None):
        self.given.append(db_session)
        if db_session is not None:
            db_session.execute(text(READ))
        return [(36, "shop")]

    async def query_database(self, **_kwargs):
        self.during.append(self.caller.in_transaction())
        return {"success": True, "sql": "SELECT count(*) AS orders FROM orders",
                "data": [{"orders": 412}], "columns": ["orders"], "row_count": 1}

    async def write_nl_audit(self, **_kwargs):
        return None


def test_a_database_question_runs_on_sessions_of_its_own(engine, monkeypatch, no_records):
    """The caller's reads have ended before it runs, and it leaves the caller's session alone."""
    with Session(engine) as db:
        service = _Questions(db)
        monkeypatch.setattr("modules.nl2sql.get_database_knowledge_service", lambda: service)
        executor = _executor(db, monkeypatch)
        executor.tool_routes = {"query_database": executor._execute_database_tool}
        result = asyncio.run(executor.execute_tool("query_database", {"query": "How many orders?"}, agent_id=1,
                                                   workspace_id=WS, caller_context={"user_id": "7"}))

    assert result["success"] is True, result
    assert service.given == [None] and service.during == [False]
