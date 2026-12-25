"""Auto is the workspace's own agent with the slug ``auto-<workspace>``, whatever a person calls it.

Renamed, it still gets the review ticket of a heartbeat that reports to it, and the ticket an agent's
note to the owner leaves for review. Both looked for an agent called "Auto" and found none.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

import core.database.database as database
from core.models import Agent, BoardTask
from core.services import notification_service
from modules.tools.discovery.handlers_notifications import notify_owner
from services.heartbeats.auto_review import file_auto_review


@pytest.fixture
def office(db_session, seed_workspace, monkeypatch):
    """A workspace that calls its Auto "Max", beside an agent it calls "Auto"."""
    ws = uuid.UUID(seed_workspace())
    common = dict(agent_type="system", status="active", configuration={}, workspace_id=ws)
    max_ = Agent(name="Max", slug=f"auto-{ws}", is_system_agent=True, **common)
    db_session.add_all([max_, Agent(name="Auto", slug=f"named-auto-{ws}", is_system_agent=True, **common)])
    db_session.commit()
    monkeypatch.setattr(database, "SessionLocal", lambda: db_session)
    monkeypatch.setattr(notification_service, "send_workspace_notification", AsyncMock(return_value=True))
    return NS(db=db_session, ws=ws, auto_id=max_.id)


def _assigned_to(office):
    return [task.assigned_agent_id for task in
            office.db.query(BoardTask).filter(BoardTask.workspace_id == office.ws, BoardTask.status == "assigned")]


def test_a_heartbeats_review_ticket_is_for_it(office):
    filed = file_auto_review(workspace_id=str(office.ws), source_agent_id=None, source_agent_name="News",
                             message="Two stories today.", link_id=None, status="ok")

    assert filed is not None
    assert _assigned_to(office) == [office.auto_id]


def test_a_note_to_the_owner_leaves_it_a_ticket(office):
    said = asyncio.run(notify_owner(office.db, office.ws, {"message": "Need a decision.", "subject": "Ad spend"}))

    assert said["success"] is True
    assert _assigned_to(office) == [office.auto_id]
