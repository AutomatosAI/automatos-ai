"""PRD-289 §5.11: a room's later run posts into its own room alone, re-checked at the door.

* The room's door re-checks every post made under a later mark, whether or not the run opened a check of its
  own: no open check is never a pass. The fixed note an agent posts when work does not run passes by name.
* A live turn's post is not re-checked there (its own turn's rules hold).
* A scheduled task's run under a room's later mark files no board ticket for an agent that runs as a CLI session.
* A post under a room's mark never falls back to the person's Auto thread and never lands in another room; under a
  later mark it lands in its own room or nowhere (a room deleted between the re-check and the post included).

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``). Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from core.models.core import Chat
from core.security.room_turn import RoomTurn, room_turn
from services.rooms import members
from services.rooms.later_runs import ASKER_LEFT, LaterRun, _its_fixed_note, refused_before_its_post
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_watches import heard  # noqa: F401

FIXTURES = (db_session, rooms_on, world, heard)
SAID = "Watch verdict (passed): the launch checklist is complete."


def _mark(world, later=True) -> RoomTurn:
    return RoomTurn(room_id=str(world.room.id), workspace_id=str(world.home), asker_id=world.ed.pk,
                    agent_id=world.scout, later=later)


def _refused(world, mark) -> object:
    with room_turn(mark):
        return refused_before_its_post(world.db, world.room.id)


# ── the door re-checks every later post ───────────────────────────────────────

def test_a_later_post_with_no_check_open_is_re_checked_at_the_door(world):
    assert _refused(world, _mark(world)) is None
    members.mark_left(world.db, world.room.id, user_id=world.ed.pk)
    settle(world.db)

    assert _refused(world, _mark(world)) == ASKER_LEFT


def test_a_later_mark_that_names_no_one_is_refused_at_the_door(world):
    from services.rooms.later_runs import NO_ASKER

    nobody = RoomTurn(room_id=str(world.room.id), workspace_id=str(world.home), asker_id=0, agent_id=world.scout,
                      later=True)

    assert _refused(world, nobody) == NO_ASKER


def test_the_fixed_note_passes_the_door_by_name(world):
    members.mark_left(world.db, world.room.id, user_id=world.ed.pk)
    settle(world.db)
    run = LaterRun(workspace_id=str(world.home), room_id=str(world.room.id), asker_id=world.ed.pk,
                   agent_id=world.scout)

    with _its_fixed_note(run):
        noted = _refused(world, _mark(world))

    assert noted is None
    assert _refused(world, _mark(world)) == ASKER_LEFT  # the pass ends with the note


def test_a_live_turns_post_is_not_re_checked_at_the_door(world):
    members.mark_left(world.db, world.room.id, user_id=world.ed.pk)
    settle(world.db)

    assert _refused(world, _mark(world, later=False)) is None


# ── no ticket from a later run ────────────────────────────────────────────────

@pytest.fixture
def cli_lane(monkeypatch):
    """The target agent runs as a CLI session; each ticket the lane would file, recorded."""
    import services.cli_ticket_lane as lane

    filed = []

    def _file(db, **kwargs):
        filed.append(kwargs)
        return NS(id=len(filed))

    monkeypatch.setattr(lane, "is_cli_agent", lambda db, agent_id: True)
    monkeypatch.setattr(lane, "file_cli_ticket", _file)
    return filed


def _trigger(mark) -> None:
    from services.scheduled_task_service import ScheduledTaskService

    with room_turn(mark):
        asyncio.run(ScheduledTaskService._trigger_agent_chat(
            workspace_id=str(uuid.uuid4()), agent_id=42, message="Post the launch checklist status",
            db=MagicMock(), origin_chat_id=None, task_id=7))


def test_a_later_run_files_no_ticket_for_a_cli_agent(cli_lane):
    later = RoomTurn(room_id=str(uuid.uuid4()), workspace_id=str(uuid.uuid4()), asker_id=9, agent_id=42, later=True)

    _trigger(later)

    assert cli_lane == []


def test_a_scheduled_task_outside_a_room_still_files_its_cli_ticket(cli_lane):
    _trigger(None)

    assert len(cli_lane) == 1


# ── a room's post lands in its room or nowhere ────────────────────────────────

def _personal(world) -> Chat:
    chat = Chat(user_id=world.ed.pk, workspace_id=world.home, title="Ed's notes")
    world.db.add(chat)
    world.db.flush()
    return chat


def _deliver(world, chat_id, mark):
    from services.chat_messenger import deliver_background_message

    with room_turn(mark):
        return deliver_background_message(
            world.db, workspace_id=world.home, text=SAID, source={"origin": "watcher", "event": "watch_verdict"},
            chat_id=str(chat_id), clerk_user_id=world.ed.clerk_id, link_type="watch", link_id="w-1",
            author_agent_id=world.scout)


def _auto_threads(world) -> int:
    return world.db.execute(text("SELECT count(*) FROM chats WHERE user_id = :u AND kind = 'auto'"),
                            {"u": world.ed.pk}).scalar_one()


def _messages(world, chat_id) -> int:
    return world.db.execute(text("SELECT count(*) FROM messages WHERE chat_id = :c"), {"c": chat_id}).scalar_one()


def test_a_later_post_into_a_room_deleted_since_lands_nowhere(world, heard):
    room_id, mark = world.room.id, _mark(world)  # plain values: the room's row is deleted next
    world.db.expunge(world.room)
    world.db.query(Chat).filter(Chat.id == room_id).delete(synchronize_session=False)
    settle(world.db)

    assert _deliver(world, room_id, mark) is None
    assert _auto_threads(world) == 0 and heard.posts == []


def test_a_later_post_never_lands_in_the_persons_own_chat(world, heard):
    personal = _personal(world)
    settle(world.db)

    assert _deliver(world, personal.id, _mark(world)) is None
    assert _messages(world, personal.id) == 0 and _auto_threads(world) == 0


def test_a_post_under_a_live_mark_never_falls_back_to_the_auto_thread(world, heard):
    assert _deliver(world, uuid.uuid4(), _mark(world, later=False)) is None
    assert _auto_threads(world) == 0


def test_a_post_with_no_mark_still_falls_back_to_the_auto_thread(world, heard):
    message = _deliver(world, uuid.uuid4(), None)

    assert message is not None and _auto_threads(world) == 1
