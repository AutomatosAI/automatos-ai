"""PRD-289 §5.11: fleet state never counts a room's Watch, for anyone.

A room's Watch is read by its room's members alone. Fleet state (``services.fleet_state``) is read by anyone in the
workspace, so its per-agent watch counts leave out every Watch that is a room's: one the server marked as a room's
(with or without its room) and one whose origin chat is a room of the workspace. Outside and inside a room's turn
alike. A Watch that is no room's is counted as before.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``). Not run locally: CI is the first run.
"""
from __future__ import annotations

from core.security.room_turn import room_turn
from services.fleet_state import get_fleet_state
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import live
from tests.helpers_prd289_watches import a_rooms_watch, a_watch, ticket

FIXTURES = (db_session, rooms_on, world)


def _scouts_watches(world) -> dict:
    state = get_fleet_state(world.db, world.home)
    assert state["watches_available"] is True
    (scout,) = [row for row in state["agents"] if row["agent_id"] == world.scout]
    return scout["watches"]


def _four_watches(world) -> None:
    a_rooms_watch(world)  # marked, reporting into the room
    a_watch(world, ticket(world), origin=world.room.id, rooms=False)  # unmarked, its origin chat a room
    a_watch(world, ticket(world))  # marked, its room gone
    a_watch(world, ticket(world), rooms=False)  # no room's
    settle(world.db)


def test_fleet_state_counts_no_rooms_watch(world):
    _four_watches(world)

    assert _scouts_watches(world)["active"] == 1


def test_fleet_state_counts_no_rooms_watch_in_a_rooms_turn(world):
    _four_watches(world)

    with room_turn(live(world)):
        assert _scouts_watches(world)["active"] == 1
