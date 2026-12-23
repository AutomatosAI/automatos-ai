"""PRD-289 Wave 4 (US-402, D12): a member mutes a room for themselves.

* ``POST /api/rooms/{room_id}/mute`` and ``DELETE /api/rooms/{room_id}/mute``: gated by ``rooms:read`` and
  an active membership (``room_for_member``). Each sets the caller's own row only, answers
  ``{"muted": bool}``, and doing it twice changes nothing.
* Who reaches them: every member (a room viewer too); 404 "Room not found" for a non-member, a holder of
  ``rooms:manage`` who is not in the room, and another workspace's person; 403 for a server key, a widget
  key and a person no longer active in the workspace (the gate); 404 "Not found" for everyone while rooms
  are off.
* The room's read and the caller's list say ``myMuted``; the answers of the member routes say it too.
* A member who leaves and is added again has a new membership, which starts unmuted.

Real Postgres, the real routers and permission gate (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

import pytest

from config import config
from services.rooms.access import ROOM_NOT_FOUND
from tests.helpers_prd289_rooms import (  # noqa: F401 - fixtures used by name
    as_, count, db_session, rooms_on, world,
)

FIXTURES = (db_session, rooms_on, world)
MUTE_CODES = {"ed": 200, "vic": 200, "watcher": 200, "outsider": 404, "boss": 404, "stranger": 404,
              "server_key": 403, "widget_key": 403, "departed": 403}
CALLS = sorted((verb, caller, code) for verb in ("post", "delete") for caller, code in MUTE_CODES.items())


def _mute(world, who: str):
    return as_(world, who).post(f"/api/rooms/{world.room.id}/mute")


def _unmute(world, who: str):
    return as_(world, who).delete(f"/api/rooms/{world.room.id}/mute")


def _muted_rows(world) -> int:
    return count(world.db, "SELECT count(*) FROM chat_members WHERE chat_id = :c AND muted", c=world.room.id)


def _is_muted(world, who: str) -> bool:
    return count(world.db, "SELECT count(*) FROM chat_members WHERE chat_id = :c AND user_id = :u "
                           "AND left_at IS NULL AND muted", c=world.room.id, u=getattr(world, who).pk) == 1


def _listed(world, who: str) -> dict:
    return {room["id"]: room for room in as_(world, who).get("/api/rooms").json()["rooms"]}


# --------------------------------------------------------------------------- who reaches the routes


@pytest.mark.parametrize("verb, caller, code", CALLS, ids=[f"{v}-{c}" for v, c, _ in CALLS])
def test_who_reaches_the_mute_routes(world, verb, caller, code):
    answer = (_mute if verb == "post" else _unmute)(world, caller)

    assert answer.status_code == code, answer.text
    if code == 404:
        assert answer.json()["detail"] == ROOM_NOT_FOUND
    if code != 200:
        assert _muted_rows(world) == 0


@pytest.mark.parametrize("call", [_mute, _unmute])
def test_both_routes_are_not_found_while_rooms_are_off(world, monkeypatch, call):
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)

    for caller in ("ed", "boss", "server_key"):
        answer = call(world, caller)
        assert (answer.status_code, answer.json()["detail"]) == (404, "Not found")
    assert _muted_rows(world) == 0


def test_another_workspaces_person_cannot_mute_this_workspaces_room(world):
    answer = _mute(world, "stranger")

    assert (answer.status_code, answer.json()["detail"]) == (404, ROOM_NOT_FOUND)
    assert _muted_rows(world) == 0


# --------------------------------------------------------------------------- what they do


def test_a_member_mutes_and_unmutes_only_their_own_membership(world):
    muted = _mute(world, "vic")

    assert (muted.status_code, muted.json()) == (200, {"muted": True})
    assert _is_muted(world, "vic") and not _is_muted(world, "ed") and _muted_rows(world) == 1

    unmuted = _unmute(world, "vic")

    assert (unmuted.status_code, unmuted.json()) == (200, {"muted": False})
    assert _muted_rows(world) == 0


def test_muting_twice_and_unmuting_twice_change_nothing(world):
    assert [_mute(world, "ed").json() for _ in range(2)] == [{"muted": True}, {"muted": True}]
    assert _muted_rows(world) == 1
    assert [_unmute(world, "ed").json() for _ in range(2)] == [{"muted": False}, {"muted": False}]
    assert _muted_rows(world) == 0


def test_a_room_viewer_may_mute(world):
    assert _mute(world, "watcher").json() == {"muted": True}
    assert _is_muted(world, "watcher")


# --------------------------------------------------------------------------- myMuted


def test_the_room_and_the_list_say_whether_the_caller_muted_it(world):
    before = as_(world, "ed").get(f"/api/rooms/{world.room.id}").json()
    assert before["myMuted"] is False
    assert _listed(world, "ed")[str(world.room.id)]["myMuted"] is False

    _mute(world, "ed")

    assert as_(world, "ed").get(f"/api/rooms/{world.room.id}").json()["myMuted"] is True
    assert _listed(world, "ed")[str(world.room.id)]["myMuted"] is True
    assert as_(world, "vic").get(f"/api/rooms/{world.room.id}").json()["myMuted"] is False
    assert _listed(world, "vic")[str(world.room.id)]["myMuted"] is False


def test_the_member_routes_answer_the_callers_own_mute(world):
    _mute(world, "ed")

    renamed = as_(world, "ed").patch(f"/api/rooms/{world.room.id}", json={"title": "Renamed"})
    removed = as_(world, "ed").delete(f"/api/rooms/{world.room.id}/members",
                                      params={"type": "agent", "id": world.scout})

    assert (renamed.status_code, renamed.json()["myMuted"]) == (200, True)
    assert (removed.status_code, removed.json()["myMuted"]) == (200, True)


def test_a_member_who_leaves_and_is_added_again_starts_unmuted(world):
    _mute(world, "vic")
    assert as_(world, "vic").post(f"/api/rooms/{world.room.id}/leave").status_code == 200

    added = as_(world, "ed").post(f"/api/rooms/{world.room.id}/members", json={"type": "user", "id": world.vic.pk})

    assert added.status_code == 201, added.text
    assert not _is_muted(world, "vic")
    assert as_(world, "vic").get(f"/api/rooms/{world.room.id}").json()["myMuted"] is False
    rows = count(world.db, "SELECT count(*) FROM chat_members WHERE chat_id = :c AND user_id = :u",
                 c=world.room.id, u=world.vic.pk)
    assert rows == 2  # the old row, left and still muted, and the new one
