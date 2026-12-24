"""The Command Center's feed and tiles count the workspace's work: each piece once, and only work.

* The routines and the finished count leave out the health rows ``heartbeat_results`` also holds.
* The finished count takes the tickets done, and no card that stands for a run counted elsewhere.
* The working count takes a running Playbook once, and a Mission once: by its steps, or by its card between them.
* The live channels are the workspace's own whose status is active, and Auto's Read is given the same figure.
* A count that cannot be read fails the tiles' answer and is never shown as 0; Auto's Read still tells the rest.
* The feed's times say they are UTC, and the first message of every listed chat is read in one query.
* The scheduler's health is read from the workspace's own heartbeats.
* The board's figures all count the same tickets, so its types and priorities add up to its total.

Real Postgres through ``db_session`` (rolled back after each test).
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from datetime import timedelta, timezone
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import event, text

import api.activity as activity
from core.models.channels import ChannelConnection
from core.models.core import BoardTask, Message, RecipeExecution
from services.activity_service import ActivityService
from services.needs_you import EVERY_ASK
from services.workspace_digest import build_digest_snapshot
from tests.test_prd291_activity_feed_agent_filter import (
    MIGRATION_ONLY,
    _agent,
    _chat,
    _hours_ago,
    _person,
    _playbook_run,
    _routine,
)

HEALTH = '[{"finding_type": "primitive_check", "primitive": "memory", "status": "green"}]'
A_WEEK = timedelta(days=7)


@pytest.fixture
def office(db_session, seed_workspace):
    """A workspace with one agent, and another workspace; the tables only migrations make, where missing."""
    for table, ddl in MIGRATION_ONLY.items():
        if not db_session.execute(text("SELECT to_regclass(:t) IS NOT NULL"), {"t": table}).scalar():
            db_session.execute(text(ddl))
    ws, other = UUID(seed_workspace()), UUID(seed_workspace())
    return NS(db=db_session, ws=ws, other=other, agent=_agent(db_session, ws, "Analyst"),
              feed=ActivityService(db_session, ws), since=_hours_ago(0) - A_WEEK)


def _health_row(office, source_type) -> None:
    office.db.execute(text(
        "INSERT INTO heartbeat_results (source_type, source_id, workspace_id, status, findings, created_at) "
        "VALUES (:st, :sid, CAST(:ws AS uuid), 'success', CAST(:f AS jsonb), :at)"),
        {"st": source_type, "sid": str(office.ws), "ws": str(office.ws), "f": HEALTH, "at": _hours_ago(1)})


def _ticket(office, status="done", hours=1.0, **fields) -> int:
    at = _hours_ago(hours).replace(tzinfo=timezone.utc)
    ticket = BoardTask(workspace_id=office.ws, title="A ticket", status=status,
                       completed_at=at if status == "done" else None, **fields)
    office.db.add(ticket)
    office.db.flush()
    return ticket.id


@contextmanager
def _statements(db):
    seen: list = []

    def record(_conn, _cursor, statement, *_rest):
        seen.append(statement)

    connection = db.connection()
    event.listen(connection, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(connection, "before_cursor_execute", record)


# --------------------------------------------------------------------------- health rows


def test_a_health_row_is_neither_a_routine_nor_finished_work(office):
    routine = _routine(office.db, office.ws, "agent", office.agent.id, 1)
    watch = _routine(office.db, office.ws, "orchestrator", office.ws, 2)
    _health_row(office, "orchestrator")
    _health_row(office, "primitive")

    assert [item["id"] for item in office.feed._fetch_routines(office.since, 50)] == [routine, watch]
    assert office.feed._count_completed(office.since) == 2


# --------------------------------------------------------------------------- finished work


def test_finished_work_counts_done_tickets_and_no_card_of_a_run_counted_elsewhere(office):
    run = _playbook_run(office.db, office.ws, [office.agent.id], 2).removeprefix("recipe-")
    office.db.query(RecipeExecution).filter(RecipeExecution.execution_id == run).update(
        {"completed_at": _hours_ago(1)})
    _ticket(office)
    _ticket(office, source_type="orchestration_task")
    for mirror, source_id in (("recipe", f"run-{uuid4().hex[:8]}"), ("orchestration", None),
                              ("heartbeat", f"agent:{office.agent.id}")):
        _ticket(office, source_type=mirror, source_id=source_id)
    _ticket(office, hours=24 * 30)
    _ticket(office, status="in_progress")

    assert office.feed._count_completed(office.since) == 3  # the Playbook run, the ticket and the Mission's step


@pytest.mark.parametrize("source_id", ["4711", None])
def test_autos_review_of_a_heartbeat_is_finished_work_of_its_own(office, source_id):
    _ticket(office, source_type="heartbeat", source_id=source_id)
    assert office.feed._count_completed(office.since) == 1


# --------------------------------------------------------------------------- work in progress


def test_a_running_playbook_is_working_once(office):
    run = _playbook_run(office.db, office.ws, [office.agent.id], 1, "running").removeprefix("recipe-")
    for source_id in (run, f"recipe:{run}:1"):  # its card and its step's ticket
        _ticket(office, status="in_progress", source_type="recipe", source_id=source_id)
    _ticket(office, status="in_progress")

    assert office.feed._count_working_now() == 2  # the Playbook and the ticket


def test_a_running_mission_is_working_once_and_still_working_between_its_steps(office):
    mission = _ticket(office, status="in_progress", source_type="orchestration")
    _ticket(office, source_type="orchestration_task", parent_task_id=mission)
    assert office.feed._count_working_now() == 1  # its card: one step is done and the next has not started

    _ticket(office, status="in_progress", source_type="orchestration_task", parent_task_id=mission)
    assert office.feed._count_working_now() == 1  # its step


# --------------------------------------------------------------------------- live channels


def test_a_channel_is_live_while_its_status_is_active(office):
    for workspace_id, status in ((office.ws, "active"), (office.ws, "inactive"), (office.ws, "error"),
                                 (office.other, "active")):
        office.db.add(ChannelConnection(workspace_id=workspace_id, platform="telegram", status=status))
    office.db.flush()

    assert office.feed.get_stats()["channels_live"] == 1
    assert build_digest_snapshot(office.db, office.ws)["counts"]["channels_live"] == 1


# --------------------------------------------------------------------------- a count that cannot be read


@pytest.mark.parametrize("unread", ["recipe_executions", "board_tasks", "channel_connections", "heartbeat_results"])
def test_a_count_that_cannot_be_read_fails_the_answer(office, monkeypatch, unread):
    """Each table a tile counts is made unreadable in turn; the answer is an error, never a 0."""
    from sqlalchemy.exc import OperationalError

    def refuse(_conn, _cursor, statement, *_rest):
        if re.search(rf"\bFROM {unread}\b", statement):
            raise OperationalError(statement, {}, Exception("unreadable"))

    monkeypatch.setattr(activity, "answers_of", lambda _db, _ctx: EVERY_ASK)
    connection = office.db.connection()
    event.listen(connection, "before_cursor_execute", refuse)
    try:
        with pytest.raises(HTTPException) as failed:
            activity.get_activity_stats(period="1d", db=office.db, ctx=NS(workspace_id=office.ws))
    finally:
        event.remove(connection, "before_cursor_execute", refuse)
    assert (failed.value.status_code, failed.value.detail) == (500, "Failed to fetch activity stats")


def test_autos_read_tells_the_rest_when_a_count_cannot_be_read(office, monkeypatch):
    def unreadable(_db, _workspace_id, **_answers):
        raise RuntimeError("unreadable")

    _ticket(office, status="failed")
    rolled_back: list = []
    monkeypatch.setattr("services.activity_service.needs_you_counts", unreadable)
    monkeypatch.setattr(office.db, "rollback", lambda: rolled_back.append(1))  # keeps what this test wrote

    stats = office.feed.get_stats(period="1d")
    assert "needs_attention" not in stats and stats["working_now"] == 0
    assert rolled_back == [1]
    assert build_digest_snapshot(office.db, office.ws)["needs_attention"] == [
        {"name": "A ticket", "reason": "Stopped and needs a look."}]


# --------------------------------------------------------------------------- the feed


def test_the_feeds_times_say_they_are_utc(office):
    _routine(office.db, office.ws, "agent", office.agent.id, 1)
    _playbook_run(office.db, office.ws, [office.agent.id], 2)

    items = office.feed.get_feed(period="7d", limit=50)["items"]
    assert {item["type"] for item in items} == {"routine", "recipe"}
    assert all(item["started_at"].endswith("+00:00") for item in items)
    (report,) = office.feed.get_agent_reports(agent_ids=[office.agent.id])["reports"]
    assert report["last_run"].endswith("+00:00")


def test_every_listed_chats_first_message_is_read_in_one_query(office):
    me = _person(office.db)
    chats = [_chat(office.db, office.ws, hours, {}, owner=me) for hours in (1, 2, 3)]
    for number, chat in enumerate(chats):
        first = office.db.query(Message).filter(Message.chat_id == UUID(chat)).one()
        first.parts, first.created_at = [{"type": "text", "text": f"first {number}"}], _hours_ago(5)
        office.db.add(Message(chat_id=UUID(chat), workspace_id=office.ws, role="user", created_at=_hours_ago(1),
                              parts=[{"type": "text", "text": "later"}]))
        office.db.add(Message(chat_id=UUID(chat), workspace_id=office.ws, role="assistant", created_at=_hours_ago(9),
                              parts=[{"type": "text", "text": "an answer"}]))
    office.db.flush()
    office.db.expire_all()

    with _statements(office.db) as seen:
        items = office.feed._fetch_chats(office.since, 50, reader_id=me)

    assert [(item["id"], item["summary"]) for item in items] == [
        (chat, f"first {number}") for number, chat in enumerate(chats)]
    assert len([s for s in seen if re.match(r"SELECT (DISTINCT ON \(messages\.chat_id\) )?messages\.", s)]) == 1


def test_the_schedulers_health_is_read_from_the_workspaces_own_heartbeats(office):
    _routine(office.db, office.other, "agent", office.agent.id, 0.5)
    assert office.feed.get_scheduler_health() == {"healthy": None, "last_fired_at": None}

    _routine(office.db, office.ws, "agent", office.agent.id, 0.5)
    assert office.feed.get_scheduler_health()["healthy"] is True


# --------------------------------------------------------------------------- the board's figures


def test_the_boards_types_and_priorities_add_up_to_its_total(office):
    for status, priority in (("inbox", "high"), ("done", "low"), ("failed", "high"), ("cancelled", "urgent")):
        _ticket(office, status=status, priority=priority, assigned_agent_id=office.agent.id)

    stats = activity.get_board_stats(period="7d", db=office.db, ctx=NS(workspace_id=office.ws))

    assert stats["total_tasks"] == 2
    assert {row["priority"]: row["count"] for row in stats["priorities"]} == {"high": 1, "low": 1}
    assert [(row["count"], row["percentage"]) for row in stats["types"]] == [(2, 100.0)]
    assert [row["task_count"] for row in stats["workload"]] == [2]
