"""Building an agent's tool list reads the stored tiers of all tools in one query, and each
tool's tier still decides what it decided when it was looked up alone."""
from __future__ import annotations

import logging
import uuid
from unittest.mock import MagicMock

import pytest
from sqlalchemy import event

from core.models.core import Agent
from core.models.tools import Tool
from core.models.workspaces import Workspace
from modules.tools import tool_router
from modules.tools.registry.tool_registry import ToolCategory, ToolRegistry, ToolSpec


@pytest.fixture()
def db():
    """A PostgreSQL session whose work is rolled back."""
    from core.database.database import SessionLocal, engine

    conn = engine.connect()
    txn = conn.begin()
    session = SessionLocal(bind=conn, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        txn.rollback()
        conn.close()


@pytest.fixture()
def shells():
    """Shell tools: an agent in the general context is offered one only when its tier says so."""
    mark = uuid.uuid4().hex[:8]
    return {tier: f"shell_{tier}_{mark}" for tier in ("system", "platform", "marketplace", "unlisted")}


@pytest.fixture()
def registry(shells):
    built = ToolRegistry()
    built.tools = {}
    for name in shells.values():
        built.register_tool(ToolSpec(
            name=name, category=ToolCategory.SHELL_COMMANDS, description=name,
            executor_class="ShellTestExecutor", executor_method="run",
        ))
    return built


def _store_tiers(db, shells):
    for tier in ("system", "platform", "marketplace"):
        db.add(Tool(name=shells[tier], category="shell", provider="test", version="1", tier=tier))
    db.flush()


def _agent(db):
    workspace_id = uuid.uuid4()
    db.add(Workspace(id=workspace_id, name=f"ws-{workspace_id.hex[:8]}", slug=f"ws-{workspace_id.hex[:8]}"))
    db.flush()
    agent = Agent(name=f"agent-{workspace_id.hex[:6]}", agent_type="custom", workspace_id=workspace_id)
    db.add(agent)
    db.flush()
    return agent


def _tool_list(db, agent):
    return tool_router._get_tools_for_agent_core(
        agent_id=agent.id, session_used=db, workspace_id=agent.workspace_id, is_admin=False,
        is_super_admin=False, query=None, narrowing=(None, None, False), trace_id="t", start_time=0.0,
    )


def _reads_of_tools(db, run):
    seen = []
    connection = db.connection()

    def note(_conn, _cursor, statement, *_rest):
        if "FROM tools" in " ".join(statement.split()):
            seen.append(statement)

    event.listen(connection, "before_cursor_execute", note)
    try:
        return run(), seen
    finally:
        event.remove(connection, "before_cursor_execute", note)


def test_one_query_reads_every_tier_of_the_list(db, registry, shells, monkeypatch):
    _store_tiers(db, shells)
    agent = _agent(db)
    monkeypatch.setattr(tool_router, "registry_get_tool_registry", lambda **_kw: registry)

    tools, reads = _reads_of_tools(db, lambda: _tool_list(db, agent))

    offered = [t["function"]["name"] for t in tools if t["function"]["name"] in shells.values()]
    assert offered == [shells["system"], shells["platform"]]
    assert len(reads) == 1


def test_a_tool_checked_alone_still_looks_its_own_tier_up(db, registry, shells):
    _store_tiers(db, shells)
    agent = _agent(db)

    allowed = {
        tier: registry.validate_tool_access(agent.id, name, db, agent.workspace_id)[0]
        for tier, name in shells.items()
    }

    assert allowed == {"system": True, "platform": True, "marketplace": False, "unlisted": False}


def test_tiers_that_cannot_be_read_leave_every_tool_to_all_its_checks(registry, shells, caplog):
    broken = MagicMock()
    broken.query.side_effect = RuntimeError("the table cannot be read")

    with caplog.at_level(logging.ERROR):
        assert registry.tool_tiers(list(shells.values()), broken) == {}

    assert any("Tool tiers could not be read" in r.getMessage() for r in caplog.records)
    assert registry.tool_tiers(list(shells.values()), None) == {}
