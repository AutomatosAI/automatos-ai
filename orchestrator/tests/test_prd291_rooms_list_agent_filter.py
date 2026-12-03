"""PRD-291 §4.3 (General lists the rooms the agent is a member of): ``GET /api/rooms?agent_id=``.

* With ``agent_id`` the list is the caller's rooms in which that agent is an active member, and no others: a room
  of the workspace the caller is not in never comes back, though it holds the agent; a membership the agent left
  does not count.
* It only narrows: another workspace's agent (in a room of its own workspace), an unknown id and an agent in
  none of the caller's rooms are the same empty list, so the answer never says that an agent exists or where.
* The filter is in the query, before ``limit``; each room is the shape the list answers without it.
* Without ``agent_id`` the list is what it was; the id is bounded as ``/api/rooms/asks`` bounds it; keys are
  refused and the route is 404 while rooms are off, as before.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``). Traced by hand, not run locally: CI is
the first run.
"""
from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import text

from api.rooms_models import ID_MAX
from config import config
from services.rooms import members
from tests.helpers_prd289_rooms import (  # noqa: F401 - fixtures used by name
    FIRST_JOINED, as_, db_session, make_room, rooms_on, settle, world,
)

FIXTURES = (db_session, rooms_on, world)


def _at(db, room, minutes: int) -> None:
    """Give ``room`` its own latest-activity time, ``minutes`` after the fixture's first: rooms made in one
    transaction share ``now()``, so the list's order never rests on that."""
    db.execute(text("UPDATE chats SET updated_at = :t WHERE id = :id"),
               {"t": FIRST_JOINED + timedelta(minutes=minutes), "id": room.id})
    db.expire_all()


def _rooms(world, who: str = "ed", **params) -> list:
    answer = as_(world, who).get("/api/rooms", params=params)
    assert answer.status_code == 200, answer.text
    return answer.json()["rooms"]


def _ids(rooms) -> list:
    return [room["id"] for room in rooms]


def _eds_rooms(world):
    """Besides ``room`` (Launch, Scout in it): ``quiet``, ed's newest room, without Scout; and Scout added to
    ``other_room``, which ed is not in. Latest activity: quiet, then other_room, then Launch."""
    quiet = make_room(world.db, world.home, world.ed.pk, title="Quiet")
    members.add_member(world.db, world.other_room, agent_id=world.scout, added_by_user_id=world.outsider.pk)
    _at(world.db, world.room, 1)
    _at(world.db, world.other_room, 2)
    _at(world.db, quiet, 3)
    settle(world.db)
    return quiet


def test_the_filter_lists_only_the_callers_rooms_that_hold_the_agent(world):
    _eds_rooms(world)

    assert _ids(_rooms(world, agent_id=world.scout)) == [str(world.room.id)]  # never other_room: ed is not in it
    assert _ids(_rooms(world, "outsider", agent_id=world.scout)) == [str(world.other_room.id)]
    assert _rooms(world, "boss", agent_id=world.scout) == []  # holds rooms:manage, but is in no room


def test_each_room_is_the_shape_the_list_answers_without_the_filter(world):
    _eds_rooms(world)

    unfiltered = {room["id"]: room for room in _rooms(world)}
    filtered = _rooms(world, agent_id=world.scout)

    assert filtered == [unfiltered[str(world.room.id)]]
    assert "members" not in filtered[0]


def test_without_the_filter_the_list_is_unchanged(world):
    quiet = _eds_rooms(world)

    assert _ids(_rooms(world)) == [str(quiet.id), str(world.room.id)]
    assert _ids(_rooms(world, limit=1)) == [str(quiet.id)]


def test_a_membership_the_agent_left_does_not_count(world):
    second = make_room(world.db, world.home, world.ed.pk, title="Second")
    members.add_member(world.db, second, agent_id=world.scout, added_by_user_id=world.ed.pk)
    members.mark_left(world.db, world.room.id, agent_id=world.scout)
    settle(world.db)

    assert _ids(_rooms(world, agent_id=world.scout)) == [str(second.id)]

    members.mark_left(world.db, second.id, agent_id=world.scout)
    settle(world.db)

    assert _rooms(world, agent_id=world.scout) == []


def test_another_workspaces_agent_an_unknown_id_and_an_agent_in_none_of_the_callers_rooms_are_all_empty(world):
    theirs = make_room(world.db, world.away, world.stranger.pk, title="Away room")
    members.add_member(world.db, theirs, agent_id=world.elsewhere, added_by_user_id=world.stranger.pk)
    members.mark_left(world.db, world.room.id, agent_id=world.scout)
    settle(world.db)

    assert _rooms(world, agent_id=world.elsewhere) == []
    assert _rooms(world, agent_id=ID_MAX) == []
    assert _rooms(world, agent_id=world.scout) == []
    assert _ids(_rooms(world, "stranger", agent_id=world.elsewhere)) == [str(theirs.id)]  # the same read, their side


def test_the_filter_runs_before_the_limit(world):
    quiet = _eds_rooms(world)
    newer = make_room(world.db, world.home, world.ed.pk, title="Newer with Scout")
    members.add_member(world.db, newer, agent_id=world.scout, added_by_user_id=world.ed.pk)
    _at(world.db, newer, 2)  # between Launch (1) and quiet (3), which is ed's newest room and holds no Scout
    settle(world.db)

    assert _ids(_rooms(world, limit=1)) == [str(quiet.id)]
    assert _ids(_rooms(world, agent_id=world.scout, limit=1)) == [str(newer.id)]
    assert _ids(_rooms(world, agent_id=world.scout, limit=2)) == [str(newer.id), str(world.room.id)]


@pytest.mark.parametrize("value", [0, -1, ID_MAX + 1, "scout", "1.5"])
def test_an_id_out_of_bounds_is_refused(world, value):
    assert as_(world, "ed").get("/api/rooms", params={"agent_id": value}).status_code == 422


@pytest.mark.parametrize("who", ["server_key", "widget_key", "departed"])
def test_keys_and_people_gone_from_the_workspace_are_refused_as_before(world, who):
    assert as_(world, who).get("/api/rooms", params={"agent_id": world.scout}).status_code == 403


def test_the_filtered_list_is_not_found_while_rooms_are_off(world, monkeypatch):
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)

    answer = as_(world, "ed").get("/api/rooms", params={"agent_id": world.scout})

    assert (answer.status_code, answer.json()["detail"]) == (404, "Not found")
