"""PRD-289 §5.11: a room's later run posts into its own room alone, re-checked at the door.

* The room's door re-checks every post made under a later mark, whether or not the run opened a check of its
  own: no open check is never a pass. The fixed note an agent posts when work does not run passes by name.
* A live turn's post is not re-checked there (its own turn's rules hold).

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``). Not run locally: CI is the first run.
"""
from __future__ import annotations

from core.security.room_turn import RoomTurn, room_turn
from services.rooms import members
from services.rooms.later_runs import ASKER_LEFT, LaterRun, _its_fixed_note, refused_before_its_post
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401

FIXTURES = (db_session, rooms_on, world)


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
