"""What the ticket tools say, and what the board shows, match what happened.

* A card filed to publish a blog post the workspace does not have waits in Review and says why; it used to close as
  Done and answer that the post was published. When the database refuses the publishing, the filing still answers.
* A list for an agent's name covers every agent of that name, switched off ones too, not one picked at random.
* An edit through platform_update_task tells the open boards, as every other change to a ticket does, and so does a
  note a person adds through it.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from core.models.core import BoardTask


@pytest.fixture
def ws(seed_workspace) -> UUID:
    return UUID(seed_workspace())


def _card(db, ws, title, agent_id=None) -> int:
    task = BoardTask(workspace_id=ws, title=title, status="inbox", priority="medium", assigned_agent_id=agent_id)
    db.add(task)
    db.flush()
    return task.id


def _agent(db, ws, name, status) -> int:
    return db.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status, configuration) VALUES "
                           "(:n, 'custom', CAST(:w AS uuid), :s, CAST('{}' AS json)) RETURNING id"),
                      {"n": name, "w": str(ws), "s": status}).scalar()


@pytest.mark.parametrize("post_id, why", [(str(uuid4()), "has no blog post"), ("no-id", "did not go through")])
def test_a_post_that_was_not_published_leaves_its_card_in_review(db_session, ws, post_id, why):
    from modules.tools.discovery.handlers_board_tasks import create_board_task

    with patch("core.services.notification_service.send_workspace_notification", new=AsyncMock()) as told:
        reply = asyncio.run(create_board_task(db_session, ws, {
            "title": "Launch post", "description": "Publish the launch post", "auto_approve": True,
            "approval_action": {"type": "publish_blog", "post_id": post_id}}))

    assert reply["status"] == "review" and "action_executed" not in reply
    assert reply["auto_approve"].startswith("not applied") and why in reply["auto_approve"]
    assert db_session.get(BoardTask, reply["task_id"]).status == "review"
    told.assert_awaited_once()


def test_a_publishing_the_database_refused_leaves_a_session_the_filing_can_go_on_with(monkeypatch):
    from modules.tools.discovery import board_task_filing as filing

    def refused(*_):
        raise OperationalError("UPDATE blog_posts", {}, Exception("the connection was lost"))

    monkeypatch.setattr(filing, "_published", refused)
    rolled_back, card = [], NS(id=7, status="review")

    answer = filing.auto_approve_on_create(
        NS(rollback=lambda: rolled_back.append(True)), uuid4(), card,
        {"approval_action": {"type": "publish_blog", "post_id": str(uuid4())}}, {"auto_approve": True}, None)

    assert answer == (None, filing.NOT_APPROVED)
    assert rolled_back == [True] and card.status == "review"


def test_a_list_by_name_holds_the_cards_of_every_agent_of_that_name(db_session, ws):
    from modules.tools.discovery.board_task_list import list_board_tasks

    off, on, other = (_agent(db_session, ws, *agent) for agent in
                      [("Scout", "inactive"), ("SCOUT", "active"), ("Scouting", "active")])
    theirs = {_card(db_session, ws, "old", off), _card(db_session, ws, "new", on)}
    _card(db_session, ws, "someone else's", other)

    listed = asyncio.run(list_board_tasks(db_session, ws, {"assigned_agent_name": "scout"}))

    assert {task["id"] for task in listed["tasks"]} == theirs and listed["total"] == 2


def test_an_edit_tells_the_open_boards(db_session, ws, monkeypatch):
    from modules.tools.discovery.handlers_board_tasks import update_board_task

    told = []
    monkeypatch.setattr("services.board_events.notify_board_event", lambda db, **event: told.append(event))
    task_id = _card(db_session, ws, "Count the stock")

    reply = asyncio.run(update_board_task(db_session, ws, {"task_id": task_id, "priority": "high"}))

    assert reply["success"] is True
    assert told == [{"workspace_id": ws, "task_id": task_id, "status": "inbox", "event": "task_updated"}]


def test_a_persons_note_tells_the_open_boards_once_it_is_written(db_session, ws, monkeypatch):
    from modules.tools.discovery.ticket_edits import _write_note

    told = []

    def notified(db, **event):
        kept = db.execute(text("SELECT runtime_ref -> 'session_notes' -> 0 ->> 'note' FROM board_tasks WHERE id = :id"),
                          {"id": event["task_id"]}).scalar()
        told.append((kept, event))

    monkeypatch.setattr("services.board_events.notify_board_event", notified)
    task_id = _card(db_session, ws, "Count the stock")

    _write_note(db_session, ws, task_id, "204 bags")

    assert told == [("204 bags", {"workspace_id": ws, "task_id": task_id, "status": "inbox", "event": "task_updated"})]
