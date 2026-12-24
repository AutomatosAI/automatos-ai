"""The description of composio_execute lists the first actions of each app the agent may use:
an app with many actions takes no place from another, and an action the workspace has switched
off is replaced by the next one."""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest

from core.composio.workspace_action_switches import DISABLED_ACTIONS_KEY
from core.models.composio_cache import AgentAppAssignment, ComposioActionCache, ComposioAppCache
from core.models.core import Agent
from core.models.tool_assignments import WorkspaceToolConfig
from core.models.workspaces import Workspace
from modules.tools.composio_action_list import ACTIONS_PER_APP, with_available_actions

SCHEMA = {"name": "composio_execute", "description": "Run an action.", "parameters": {}}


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
def apps(db):
    """Two apps whose names sort one before the other; the first has more than a hundred actions."""
    mark = uuid.uuid4().hex[:8].upper()
    big, small = f"AAA{mark}", f"ZZZ{mark}"
    for app in (big, small):
        db.add(ComposioAppCache(
            app_name=app, app_slug=app.lower(), display_name=app, categories=[], auth_schemes=[],
        ))
    db.flush()
    for app, count in ((big, 130), (small, 3)):
        db.add_all(ComposioActionCache(
            app_name=app, action_name=f"{app}_{n:03d}", action_slug=f"{app}-{n:03d}".lower(),
            display_name=f"Action {n:03d}", description=f"Does {n}. " + "x" * 200, parameters={},
        ) for n in range(count))
    db.flush()
    return big, small


@pytest.fixture()
def agent(db, apps):
    workspace_id = uuid.uuid4()
    db.add(Workspace(id=workspace_id, name=f"ws-{workspace_id.hex[:8]}", slug=f"ws-{workspace_id.hex[:8]}"))
    db.flush()
    row = Agent(name=f"agent-{workspace_id.hex[:6]}", agent_type="custom", workspace_id=workspace_id)
    db.add(row)
    db.flush()
    db.add_all(AgentAppAssignment(agent_id=row.id, app_name=app, app_type="EXTERNAL", is_active=True) for app in apps)
    db.flush()
    return row


def _description(db, agent):
    return with_available_actions(SCHEMA, db, agent.id, agent.workspace_id, "t")["description"]


def _listed(description, app):
    return [line for line in description.splitlines() if line.startswith(f"  - {app}_")]


def test_an_app_with_many_actions_leaves_the_next_one_its_place(db, apps, agent):
    big, small = apps

    description = _description(db, agent)

    assert [line.split(":")[0] for line in _listed(description, big)] == [
        f"  - {big}_{n:03d}" for n in range(ACTIONS_PER_APP)
    ]
    assert len(_listed(description, small)) == 3
    assert description.index(f"{big} actions:") < description.index(f"{small} actions:")


def test_the_text_keeps_its_form_and_the_given_schema_is_left_alone(db, apps, agent):
    big, _small = apps

    description = _description(db, agent)

    head = "Run an action.\n\nAvailable actions (use exact action_name):"
    assert description.startswith(f"{head}\n{big} actions:\n  - {big}_000: Does 0. x")
    assert all(len(line.split(": ", 1)[1]) == 80 for line in _listed(description, big))
    assert SCHEMA["description"] == "Run an action."


def test_switched_off_actions_are_replaced_by_the_next_ones(db, apps, agent):
    big, _small = apps
    off = [f"{big}_{n:03d}" for n in range(12)]
    db.add(WorkspaceToolConfig(
        workspace_id=agent.workspace_id, tool_id=big.lower(), display_name=big, enabled=True,
        configuration={DISABLED_ACTIONS_KEY: off},
    ))
    db.flush()

    lines = _listed(_description(db, agent), big)

    assert [line.split(":")[0] for line in lines] == [f"  - {big}_{n:03d}" for n in range(12, 12 + ACTIONS_PER_APP)]


def test_a_list_that_cannot_be_read_leaves_the_plain_description():
    broken = MagicMock()
    broken.query.side_effect = RuntimeError("no database")

    assert with_available_actions(SCHEMA, broken, 1, uuid.uuid4(), "t") is SCHEMA
