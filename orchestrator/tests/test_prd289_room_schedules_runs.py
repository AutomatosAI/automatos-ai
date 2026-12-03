"""PRD-289 §5.3, §5.11: a room's scheduled task runs later under the room's rule and posts back into the room.

When a room's row fires (``ScheduledTaskService._deliver``), before anything runs, it is checked again: the room
exists; the person it was set for is still a shown member who may post there and may run agents in the
workspace; its agent is still a member able to answer; a row that names no person does not run.

* When the check passes, the agent's run and its post both run under the room's mark, ``later`` set; the agent
  is the post's author; its prompt is the task's words and the note that the room reads its reply.
* When it fails, the agent is not run: the task is paused with the reason in ``last_error``, and the agent says
  so in the room while it is still a member there.
* In that later run, a call that would raise a card is refused, and no grant row is written.
* A room deleted cancels its tasks with it.
* A task set from a personal chat, or from nowhere, runs exactly as before: no mark, the same prompt.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``); the agent's run is a recorded fake,
the post is real. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from core.models.core import Chat
from core.security.room_turn import NO_ONE_TO_ASK, current_room_turn, room_turn
from services.rooms import members
from services.rooms.later_runs import AGENT_GONE, ASKER_LEFT, ASKER_MAY_NOT_RUN_AGENTS, NO_ASKER, ROOM_GONE
from services.rooms.schedules import PAUSED_ERROR, PAUSED_NOTE
from services.scheduled_task_service import ScheduledTaskService
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import WORDS, a_row, quiet, tasks, the_row  # noqa: F401

FIXTURES = (db_session, rooms_on, world, tasks, quiet)
SAID = "Checklist: 3 of 5 done."
PROBE = "platform_prd289_later_probe"


@pytest.fixture
def ran(monkeypatch):
    """The agent's runs, each with the mark it ran under, and each room post with the mark it was made under.
    Chat and room events and the owner's notice are recorded instead of sent."""
    import modules.agents.factory.agent_factory as factory_mod
    import services.board_events as board_events
    import services.notification_events.auto_message as auto_message
    import services.rooms.background as background

    seen = NS(runs=[], posts=[])

    class _Factory:
        def __init__(self, db_session=None):
            pass

        async def execute_with_prompt(self, **kwargs):
            seen.runs.append((kwargs, current_room_turn()))
            return {"response": SAID}

    real_post = background.post_into_room

    def _post(db, room, **kwargs):
        seen.posts.append((kwargs.get("author_agent_id"), current_room_turn()))
        return real_post(db, room, **kwargs)

    monkeypatch.setattr(factory_mod, "AgentFactory", _Factory)
    monkeypatch.setattr(background, "post_into_room", _post)
    monkeypatch.setattr(board_events, "notify_chat_event", lambda db, **kw: None)
    monkeypatch.setattr(board_events, "notify_room_event", lambda db, **kw: None)
    monkeypatch.setattr(auto_message, "announce", lambda message, source: None)
    return seen


def _rooms_row(world, asker=None) -> int:
    asker = world.ed if asker is None else asker
    task_id = a_row(world, origin=world.room.id, payload={"origin_room": {"asker_id": asker.pk}})
    settle(world.db)
    return task_id


def _fire(world, task_id):
    asyncio.run(ScheduledTaskService._deliver(world.db, the_row(world, task_id), task_id))


def _room_posts(world):
    world.db.expire_all()
    return world.db.execute(text("SELECT author_agent_id, parts FROM messages WHERE chat_id = :c ORDER BY id"),
                            {"c": world.room.id}).fetchall()


# ── it runs ───────────────────────────────────────────────────────────────────

def test_a_rooms_task_runs_and_posts_under_the_rooms_later_mark(tasks, quiet, ran):
    world = tasks
    task_id = _rooms_row(world)

    _fire(world, task_id)

    (kwargs, mark), = ran.runs
    assert mark is not None and mark.later is True
    assert (mark.room_id, mark.workspace_id) == (str(world.room.id), str(world.home))
    assert (mark.asker_id, mark.agent_id) == (world.ed.pk, world.scout)
    assert kwargs["agent"] == world.scout
    assert ran.posts == [(world.scout, mark)]
    (author, parts), = _room_posts(world)
    assert author == world.scout and parts[0]["text"] == SAID


def test_its_prompt_is_the_tasks_words_and_the_rooms_note(tasks, quiet, ran):
    world = tasks
    task_id = _rooms_row(world)

    _fire(world, task_id)

    prompt = ran.runs[0][0]["prompt"]
    assert prompt.startswith(f"[Scheduled task {task_id}] {WORDS}\n\n")
    assert '"Launch"' in prompt and "all its members read it" in prompt


def test_a_rooms_task_is_known_by_its_origin_alone(tasks, quiet, ran):
    """A row posting back to a room with no recorded person is a room's, and runs nothing."""
    world = tasks
    task_id = a_row(world, origin=world.room.id)
    settle(world.db)

    _fire(world, task_id)

    assert ran.runs == []
    assert the_row(world, task_id).status == "paused"
    assert the_row(world, task_id).last_error == PAUSED_ERROR.format(reason=NO_ASKER)


# ── the re-check ──────────────────────────────────────────────────────────────

def _left_the_room(world):
    members.mark_left(world.db, world.room.id, user_id=world.ed.pk)


def _left_the_workspace(world):
    world.db.execute(text("UPDATE workspace_members SET is_active = false WHERE user_id = :u"), {"u": world.ed.pk})


def _now_a_viewer(world):
    world.db.execute(text("UPDATE workspace_members SET role = 'viewer' WHERE user_id = :u"), {"u": world.ed.pk})


def _agent_removed(world):
    members.mark_left(world.db, world.room.id, agent_id=world.scout)


def _agent_switched_off(world):
    world.db.execute(text("UPDATE agents SET status = 'inactive' WHERE id = :a"), {"a": world.scout})


def _room_deleted(world):
    world.db.query(Chat).filter(Chat.id == world.room.id).delete(synchronize_session=False)


@pytest.mark.parametrize("change, reason, noted", [
    (_left_the_room, ASKER_LEFT, True),
    (_left_the_workspace, ASKER_LEFT, True),
    (_now_a_viewer, ASKER_MAY_NOT_RUN_AGENTS, True),
    (_agent_removed, AGENT_GONE, False),
    (_agent_switched_off, AGENT_GONE, True),
    (_room_deleted, ROOM_GONE, False),
], ids=["creator left the room", "creator removed from the workspace", "creator now a viewer",
        "agent removed from the room", "agent switched off", "room deleted"])
def test_a_rooms_task_that_fails_its_check_is_paused_and_not_run(tasks, quiet, ran, change, reason, noted):
    world = tasks
    task_id = _rooms_row(world)
    change(world)
    settle(world.db)

    _fire(world, task_id)

    assert ran.runs == []
    row = the_row(world, task_id)
    assert (row.status, row.last_error) == ("paused", PAUSED_ERROR.format(reason=reason))
    note = PAUSED_NOTE.format(task_id=task_id, reason=reason)
    if noted:
        assert [(a, p[0]["text"]) for a, p in _room_posts(world)] == [(world.scout, note)]
        assert ran.posts[0][1].later is True
    else:
        assert ran.posts == []


def test_a_task_set_for_a_room_viewer_does_not_run(tasks, quiet, ran):
    world = tasks
    task_id = _rooms_row(world, world.watcher)  # an editor of the workspace who only watches the room

    _fire(world, task_id)

    assert ran.runs == [] and the_row(world, task_id).last_error == PAUSED_ERROR.format(reason=ASKER_LEFT)


def test_a_task_with_no_recorded_person_does_not_run(tasks, quiet, ran):
    world = tasks
    task_id = a_row(world, origin=world.room.id, payload={"origin_room": {"asker_id": "12"}})
    settle(world.db)

    _fire(world, task_id)

    assert ran.runs == [] and the_row(world, task_id).last_error == PAUSED_ERROR.format(reason=NO_ASKER)


# ── a later run never waits for a person ──────────────────────────────────────

@pytest.fixture
def asking_probe(monkeypatch, tasks):
    """A read allowed in a room that must be confirmed before it runs (its card's kind: the confirmation
    gate), and one only the owner's click runs (the owner-only gate). Reads on the later run's list
    (``room_reads.READ_IN_A_LATER_RUN``): a later run refuses every other action by its name before any card
    (``test_prd289_room_later_runs_read_only``), so only a listed read can reach a card's gate."""
    from modules.tools.discovery import owner_only, room_reads
    from modules.tools.discovery.action_registry import ActionDefinition, get_action_registry

    live = get_action_registry()
    live.get_all()
    for name, confirm in ((PROBE, True), (PROBE + "_owner", False)):
        monkeypatch.setitem(live._actions, name, ActionDefinition(
            name=name, description="PRD-289 probe", category="t", permission_level="read",
            parameters={"type": "object", "properties": {}, "required": []}, requires_confirmation=confirm))
    monkeypatch.setattr(room_reads, "ALLOWED_IN_A_ROOM", room_reads.ALLOWED_IN_A_ROOM | {PROBE, PROBE + "_owner"})
    monkeypatch.setattr(room_reads, "READ_IN_A_LATER_RUN", room_reads.READ_IN_A_LATER_RUN | {PROBE, PROBE + "_owner"})
    monkeypatch.setattr(owner_only, "OWNER_ONLY_ACTIONS", owner_only.OWNER_ONLY_ACTIONS | {PROBE + "_owner"})
    return tasks


def _grants(world) -> int:
    return world.db.execute(text("SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"),
                            {"w": str(world.home)}).scalar_one()


@pytest.mark.parametrize("action", [PROBE, PROBE + "_owner"], ids=["a confirmation card", "an owner-only card"])
def test_a_card_in_a_later_run_is_refused_and_no_grant_is_made(asking_probe, action):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor
    from services.rooms.schedules import the_later_run

    world = asking_probe
    task_id = _rooms_row(world)
    executor = PlatformActionExecutor(world.db, world.home)
    executor._full_autonomy = lambda: False
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[action] = handler

    with room_turn(the_later_run(the_row(world, task_id)).mark()):
        answer = asyncio.run(executor.execute(action, {}, {}))

    assert answer["success"] is False and answer["error"] == NO_ONE_TO_ASK
    assert "requires_confirmation" not in answer
    handler.assert_not_called()
    assert _grants(world) == 0


# ── a room deleted ────────────────────────────────────────────────────────────

def test_a_deleted_room_cancels_its_tasks_and_no_other(tasks, quiet):
    from services.rooms.manage import delete_room

    world = tasks
    active, paused = _rooms_row(world), a_row(world, origin=world.room.id, status="paused")
    elsewhere, done = a_row(world, origin=world.other_room.id), a_row(world, origin=world.room.id, status="completed")
    settle(world.db)

    delete_room(world.db, world.room, actor_id=world.ed.pk)

    status = {task: the_row(world, task).status for task in (active, paused, elsewhere, done)}
    assert status == {active: "cancelled", paused: "cancelled", elsewhere: "active", done: "completed"}


# ── any other task runs as before ─────────────────────────────────────────────

def test_a_task_set_from_a_personal_chat_runs_as_before_with_no_mark(tasks, quiet, ran):
    world = tasks
    personal = Chat(user_id=world.ed.pk, workspace_id=world.home, title=f"personal-{uuid.uuid4().hex[:8]}")
    world.db.add(personal)
    world.db.flush()
    task_id = a_row(world, origin=personal.id)
    settle(world.db)

    _fire(world, task_id)

    (kwargs, mark), = ran.runs
    assert mark is None and kwargs["prompt"] == f"[Scheduled task {task_id}] {WORDS}"
    assert ran.posts == [] and the_row(world, task_id).status == "active"


def test_a_task_from_nowhere_runs_as_before_with_no_mark(tasks, quiet, ran):
    world = tasks
    task_id = a_row(world)
    settle(world.db)

    _fire(world, task_id)

    (kwargs, mark), = ran.runs
    assert mark is None and kwargs["prompt"] == f"[Scheduled task {task_id}] {WORDS}"
    assert the_row(world, task_id).status == "active"
