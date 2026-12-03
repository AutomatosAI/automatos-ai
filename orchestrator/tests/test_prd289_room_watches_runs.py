"""PRD-289 §5.3, §5.11: a room's Watch is checked later under the room's rule and reports into the room alone.

* Each check of a room's Watch (``WatchTicker._check_watch``) is re-checked first: the room exists; the person it
  was set for (read back from ``created_by``) is still a shown member who may post there and may run agents; its
  agent is still a member able to answer; its ticket is still on this workspace's board. When that passes, the
  whole check runs under the room's mark, ``later`` set, and its verdict is posted into the room as the agent.
  When it fails, the Watch is closed with the reason, the decision step does not run, and the agent says so in
  the room while it is still a member there.
* Its verdict is re-checked again at the room's door just before it is posted: a person who left the room while
  the check ran gets no post there.
* Its report on a cancelled ticket (``_say_cancelled_in_chat``) is re-checked and said under the room's mark,
  even from inside another room's turn, whose mark is back afterwards.
* A room's Watch rings no bell (so sends no push, Telegram or Slack message): it is told in its room alone.
* In a room's later run a Playbook re-run, a Mission action and a ticket re-run do nothing, and park no grant.
* A room deleted cancels its live Watches.
* A Watch that is no room's is checked and told exactly as before, with no mark.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``); the judge is switched off (a Watch
closes on its ticket's outcome, as when the judge is unavailable). Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from core.models.core import BoardTask, Chat
from core.models.watches import Watch
from core.security.room_turn import RoomTurn, current_room_turn, room_turn
from services.rooms import members
from services.rooms.later_runs import AGENT_GONE, ASKER_LEFT, ASKER_MAY_NOT_RUN_AGENTS, NO_ASKER, ROOM_GONE
from services.rooms.watch_runs import CLOSED_NOTE, CLOSED_VERDICT, NOTHING_LATER, UNREPORTED_NOTE
from services.rooms.watches import TICKET_GONE
from services.watch_ticker import WatchTicker
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import live
from tests.helpers_prd289_watches import a_rooms_watch, a_watch, heard, room_lines, ticket  # noqa: F401

FIXTURES = (db_session, rooms_on, world, heard)
NOW = datetime(2030, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def judged(monkeypatch):
    """The decision step with no judge (a Watch closes on its ticket's outcome) and each check's mark recorded."""
    from services.watch_decider import WatchDecider

    marks = []

    async def _no_judge(self, db, watch):
        marks.append(current_room_turn())
        return None

    monkeypatch.setattr(WatchDecider, "_score", _no_judge)
    monkeypatch.setattr(WatchDecider, "_placeholders", lambda self, db, watch: [])
    return marks


def _done(world, ticket_id):
    world.db.execute(text("UPDATE board_tasks SET status = 'done' WHERE id = :id"), {"id": ticket_id})


def _check(world, watch):
    world.db.expire_all()
    asyncio.run(WatchTicker()._check_watch(world.db, world.db.get(Watch, watch.id), NOW))
    world.db.expire_all()
    return world.db.get(Watch, watch.id)


# ── a check that runs ─────────────────────────────────────────────────────────

def test_a_rooms_watch_is_checked_under_the_rooms_later_mark_and_its_verdict_posted_there(world, heard, judged):
    ticket_id = ticket(world)
    watch = a_rooms_watch(world, ticket_id)
    _done(world, ticket_id)
    settle(world.db)

    after = _check(world, watch)

    (mark,) = judged
    assert mark.later is True and (mark.room_id, mark.asker_id, mark.agent_id) == (
        str(world.room.id), world.ed.pk, world.scout)
    assert after.status == "passed"
    (author, said), = room_lines(world)
    assert author == world.scout and said.startswith("Watch verdict (passed)")
    assert [(room, agent, turn) for room, agent, turn in heard.posts] == [(world.room.id, world.scout, mark)]


def test_a_rooms_watch_rings_no_bell(world, heard, judged):
    ticket_id = ticket(world)
    watch = a_rooms_watch(world, ticket_id)
    _done(world, ticket_id)
    settle(world.db)

    _check(world, watch)

    assert heard.bells == []


def test_a_watch_that_is_no_rooms_is_checked_and_rung_as_before(world, heard, judged):
    ticket_id = ticket(world)
    watch = a_watch(world, ticket_id, rooms=False)
    _done(world, ticket_id)
    settle(world.db)

    after = _check(world, watch)

    assert judged == [None] and after.status == "passed"
    assert [bell["event_type"] for bell in heard.bells] == ["watch_verdict"]
    assert room_lines(world) == []


def test_a_rooms_watch_whose_person_leaves_after_its_check_began_posts_nothing(world, heard, monkeypatch):
    """The re-check passed and the check began; the person left before the verdict was posted. The door reads the
    re-check again for the Watch's post, with no check of its own open, and saves nothing."""
    from services.watch_decider import WatchDecider

    async def _leaves(self, db, watch):
        members.mark_left(db, world.room.id, user_id=world.ed.pk)
        return None

    monkeypatch.setattr(WatchDecider, "_score", _leaves)
    monkeypatch.setattr(WatchDecider, "_placeholders", lambda self, db, watch: [])
    ticket_id = ticket(world)
    watch = a_rooms_watch(world, ticket_id)
    _done(world, ticket_id)
    settle(world.db)

    _check(world, watch)

    ((room, agent, mark),) = heard.posts  # the verdict reached the door under the later mark
    assert (room, agent, mark.later) == (world.room.id, world.scout, True)
    assert room_lines(world) == [] and heard.bells == []


# ── the re-check ──────────────────────────────────────────────────────────────

def _left_the_room(world, ticket_id):
    members.mark_left(world.db, world.room.id, user_id=world.ed.pk)


def _left_the_workspace(world, ticket_id):
    world.db.execute(text("UPDATE workspace_members SET is_active = false WHERE user_id = :u"), {"u": world.ed.pk})


def _now_a_viewer(world, ticket_id):
    world.db.execute(text("UPDATE workspace_members SET role = 'viewer' WHERE user_id = :u"), {"u": world.ed.pk})


def _agent_removed(world, ticket_id):
    members.mark_left(world.db, world.room.id, agent_id=world.scout)


def _room_deleted(world, ticket_id):
    world.db.query(Chat).filter(Chat.id == world.room.id).delete(synchronize_session=False)


def _ticket_deleted(world, ticket_id):
    world.db.query(BoardTask).filter(BoardTask.id == ticket_id).delete(synchronize_session=False)


@pytest.mark.parametrize("change, reason, noted", [
    (_left_the_room, ASKER_LEFT, True),
    (_left_the_workspace, ASKER_LEFT, True),
    (_now_a_viewer, ASKER_MAY_NOT_RUN_AGENTS, True),
    (_agent_removed, AGENT_GONE, False),
    (_room_deleted, ROOM_GONE, False),
    (_ticket_deleted, TICKET_GONE, True),
], ids=["creator left the room", "creator removed from the workspace", "creator now a viewer",
        "agent removed from the room", "room deleted", "ticket gone"])
def test_a_rooms_watch_that_fails_its_check_is_closed_and_not_checked(world, heard, judged, change, reason, noted):
    ticket_id = ticket(world)
    watch = a_rooms_watch(world, ticket_id)
    _done(world, ticket_id)
    settle(world.db)
    change(world, ticket_id)
    settle(world.db)

    after = _check(world, watch)

    assert judged == []  # the decision step never ran
    assert (after.status, after.final_verdict) == ("cancelled", CLOSED_VERDICT.format(reason=reason))
    assert heard.bells == []
    if noted:
        assert room_lines(world) == [(world.scout, CLOSED_NOTE.format(watch_id=watch.id, reason=reason))]
        assert heard.posts[0][2].later is True
    else:
        assert heard.posts == []


def test_a_rooms_watch_whose_person_is_no_one_is_closed(world, heard, judged):
    watch = a_rooms_watch(world, created_by="user_nobody_" + uuid.uuid4().hex[:8])
    settle(world.db)

    after = _check(world, watch)

    assert judged == [] and after.final_verdict == CLOSED_VERDICT.format(reason=NO_ASKER)


# ── the cancelled report ──────────────────────────────────────────────────────

def _cancelled(world, watch, mark=None):
    from services.watch_service import _say_cancelled_in_chat

    with room_turn(mark):
        _say_cancelled_in_chat(world.db, world.db.get(Watch, watch.id), "board_task", watch.target_id,
                               "stopped by its owner")
        return current_room_turn()


def test_a_cancelled_report_is_said_in_the_room_under_its_mark_and_the_outer_mark_is_back(world, heard):
    watch = a_rooms_watch(world)
    members.add_member(world.db, world.other_room, user_id=world.ed.pk, added_by_user_id=world.outsider.pk)
    settle(world.db)
    outer = live(world, world.ed, world.other_room)

    after = _cancelled(world, watch, outer)

    assert after == outer
    ((room, agent, mark),) = heard.posts
    assert (room, agent, mark.later, mark.room_id) == (world.room.id, world.scout, True, str(world.room.id))
    (author, said), = room_lines(world)
    assert author == world.scout and "ended: cancelled" in said
    assert heard.bells == []


def test_a_cancelled_report_that_fails_the_check_is_a_note_instead(world, heard):
    watch = a_rooms_watch(world)
    members.mark_left(world.db, world.room.id, user_id=world.ed.pk)
    settle(world.db)

    _cancelled(world, watch)

    assert room_lines(world) == [(world.scout, UNREPORTED_NOTE.format(watch_id=watch.id, reason=ASKER_LEFT))]


# ── no work from a later run ──────────────────────────────────────────────────

LATER = RoomTurn(room_id=str(uuid.uuid4()), workspace_id=str(uuid.uuid4()), asker_id=9, agent_id=42, later=True)


def test_a_later_run_launches_no_rerun_and_parks_no_grant():
    from services.watch_rerun import request_rerun

    db = MagicMock()
    with room_turn(LATER):
        outcome = asyncio.run(request_rerun(db, workspace_id=uuid.uuid4(), recipe=MagicMock(), original=MagicMock()))

    assert (outcome.launched, outcome.execution_id, outcome.grant_id, outcome.message) == (
        False, None, None, NOTHING_LATER)
    db.add.assert_not_called()


@pytest.mark.parametrize("act", ["run_mission_action", "run_board_task_action"])
def test_a_later_run_takes_no_action_and_parks_no_grant(act):
    import services.watch_actions as watch_actions

    db = MagicMock()
    with room_turn(LATER):
        outcome = asyncio.run(getattr(watch_actions, act)(db, MagicMock(), "rerun", diagnosis="below the bar"))

    assert (outcome.executed, outcome.parked, outcome.escalated, outcome.grant_id) == (False, False, False, None)
    assert outcome.error == NOTHING_LATER
    db.add.assert_not_called()


# ── a room deleted ────────────────────────────────────────────────────────────

def test_a_deleted_room_cancels_its_live_watches_and_no_other(world, heard):
    from services.rooms.manage import delete_room

    rooms, others = a_rooms_watch(world), a_watch(world, ticket(world), rooms=False)
    elsewhere = a_watch(world, ticket(world), origin=world.other_room.id)
    settle(world.db)

    delete_room(world.db, world.room, actor_id=world.ed.pk)

    world.db.expire_all()
    status = {w.id: world.db.get(Watch, w.id).status for w in (rooms, others, elsewhere)}
    assert status == {rooms.id: "cancelled", others.id: "watching", elsewhere.id: "watching"}
