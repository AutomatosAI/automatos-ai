"""PRD-289 §5.3, §5.11: a report-only Watch on a board ticket, set or cancelled in a room's live turn.

* Set: its target a board ticket of this workspace (a Mission, a Playbook run or a scheduled Playbook refused);
  a policy that only reports, stored with no allowed actions and no action budget; its agent the calling agent,
  a member of the room; its origin the room the mark names; the person it is for the mark's asker, written by
  the server into ``created_by`` (their Clerk id, else their email on the local edition, read back by
  ``resolve_recorded_person`` on both), whatever the call carries; a ticket another chat watches refused without
  naming that Watch; at most ``ROOM_MAX_WATCHES`` live in the room; one ``room:watch_set`` audit row, never the
  title or the criteria.
* Cancelled: only a Watch set in this room, with a ``room:watch_cancelled`` row; any other id answers as one that
  does not exist, before any gate or card, and is left as it was.
* Outside a room a Watch is set and cancelled as before.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``). Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from config import config
from core.auth.actor import resolve_recorded_person
from core.models.watches import Watch
from core.security.room_turn import RoomTurn, room_turn
from modules.tools.discovery import handlers_watches
from modules.tools.discovery.room_watches import (AGENT_NOT_HERE, ALREADY_WATCHED, NO_ASKER_HERE, NO_TICKET,
                                                  NOT_THIS_ROOM, ONLY_A_TICKET, REPORTS_ONLY, ROOM_FULL)
from services.rooms import members
from services.rooms.audit import ROOM_WATCH_CANCELLED, ROOM_WATCH_SET
from services.rooms.watches import ROOM_KEY
from tests.helpers_prd289_rooms import agent, db_session, rooms_on, settle, world  # noqa: F401
from tests.helpers_prd289_schedules import live, room_audit
from tests.helpers_prd289_watches import CRITERIA, TITLE, a_watch, no_clerk_person, ticket, watches

FIXTURES = (db_session, rooms_on, world)
CANCEL = "platform_cancel_watch"


def _ask(world, ticket_id, mark=None, **params):
    """``platform_create_watch`` as the executor hands it on, in the room's turn ``mark`` (Ed's mention)."""
    call = {"target_type": "board_task", "target_id": str(ticket_id), "title": TITLE, "success_criteria": CRITERIA,
            "_agent_id": world.scout, "_origin_chat_id": str(world.room.id), **params}
    with room_turn(mark if mark is not None else live(world)):
        return asyncio.run(handlers_watches.create_watch(world.db, world.home, call))


def _the_watch(world, watch_id) -> Watch:
    world.db.expire_all()
    return world.db.get(Watch, uuid.UUID(str(watch_id)))


# ── set ───────────────────────────────────────────────────────────────────────

def test_a_watch_set_in_a_room_reports_to_it_for_its_asker_and_only_reports(world):
    answer = _ask(world, ticket(world))

    assert answer["success"] is True and answer["existing"] is False, answer
    watch = _the_watch(world, answer["watch"]["id"])
    assert (watch.origin_chat_id, watch.owner_agent_id) == (world.room.id, world.scout)
    assert watch.created_by == world.ed.clerk_id
    assert (watch.policy, watch.allowed_actions, watch.action_budget) == ("run_and_report", [], 0)
    assert watch.lineage[0][ROOM_KEY] is True


def test_the_person_it_is_for_and_its_reach_are_the_rooms_whatever_the_call_says(world):
    answer = _ask(world, ticket(world), _created_by=world.boss.clerk_id, created_by=world.boss.clerk_id,
                  allowed_actions=["rerun", "escalate"], action_budget=5)

    watch = _the_watch(world, answer["watch"]["id"])
    assert watch.created_by == world.ed.clerk_id
    assert (watch.allowed_actions, watch.action_budget) == ([], 0)


def test_the_person_is_read_back_on_the_hosted_edition_by_their_clerk_id(world):
    answer = _ask(world, ticket(world))

    assert resolve_recorded_person(world.db, _the_watch(world, answer["watch"]["id"]).created_by) == world.ed.pk


def test_the_person_is_read_back_on_the_local_edition_by_their_email(world, monkeypatch):
    lo = no_clerk_person(world)
    members.add_member(world.db, world.room, user_id=lo.pk, added_by_user_id=world.ed.pk)
    settle(world.db)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")

    answer = _ask(world, ticket(world), live(world, lo))

    watch = _the_watch(world, answer["watch"]["id"])
    assert watch.created_by == lo.email
    assert resolve_recorded_person(world.db, watch.created_by) == lo.pk


@pytest.mark.parametrize("policy", ["run_and_report", "watch_change", "persistent"])
def test_each_policy_that_only_reports_is_set(world, policy):
    answer = _ask(world, ticket(world), policy=policy)

    assert _the_watch(world, answer["watch"]["id"]).policy == policy


def test_its_audit_row_names_the_asker_and_never_the_title_or_criteria(world):
    answer = _ask(world, ticket(world))

    (row,) = room_audit(world, ROOM_WATCH_SET)
    assert (row.user_id, row.resource_id) == (world.ed.pk, str(world.room.id))
    assert row.details["watchId"] == answer["watch"]["id"] and row.details["targetType"] == "board_task"
    assert TITLE not in json.dumps(row.details) and CRITERIA not in json.dumps(row.details)


@pytest.mark.parametrize("target_type", ["mission", "playbook_execution", "scheduled_playbook"])
def test_a_watch_on_anything_but_a_ticket_is_not_set_from_a_room(world, target_type):
    assert _ask(world, "7", target_type=target_type) == {"success": False, "error": ONLY_A_TICKET}
    assert watches(world) == 0


def test_a_watch_that_would_act_is_not_set_from_a_room(world):
    assert _ask(world, ticket(world), policy="score_and_improve") == {"success": False, "error": REPORTS_ONLY}
    assert watches(world) == 0


def test_a_watch_kept_by_an_agent_outside_the_room_is_not_set(world):
    lurker = agent(world.db, world.home, "Lurker")
    settle(world.db)

    assert _ask(world, ticket(world), _agent_id=lurker) == {"success": False, "error": AGENT_NOT_HERE}
    assert watches(world) == 0


@pytest.mark.parametrize("origin", ["other_room", "none"])
def test_a_watch_that_would_report_elsewhere_is_not_set(world, origin):
    where = str(world.other_room.id) if origin == "other_room" else None

    assert _ask(world, ticket(world), _origin_chat_id=where) == {"success": False, "error": NOT_THIS_ROOM}


def test_a_ticket_of_another_workspace_is_not_watched_from_a_room(world):
    theirs = ticket(world, world.away)

    assert _ask(world, theirs) == {"success": False, "error": NO_TICKET.format(target_id=theirs)}
    assert watches(world) == 0


def test_a_ticket_another_chat_watches_is_refused_without_naming_that_watch(world):
    watched = ticket(world)
    a_watch(world, watched, created_by=world.boss.clerk_id, rooms=False)
    settle(world.db)

    answer = _ask(world, watched)

    assert answer == {"success": False, "error": ALREADY_WATCHED}
    assert watches(world) == 1


def test_a_room_holds_at_most_its_cap_of_live_watches(world, monkeypatch):
    monkeypatch.setattr(config, "ROOM_MAX_WATCHES", 1)
    assert _ask(world, ticket(world))["success"] is True

    assert _ask(world, ticket(world)) == {"success": False, "error": ROOM_FULL.format(cap=1)}
    assert watches(world) == 1


def test_a_mark_that_names_no_asker_sets_nothing(world):
    nobody = RoomTurn(room_id=str(world.room.id), workspace_id=str(world.home), asker_id=0, agent_id=world.scout)

    assert _ask(world, ticket(world), nobody) == {"success": False, "error": NO_ASKER_HERE}


def test_outside_a_room_a_watch_is_set_as_before(world):
    with room_turn(None):
        answer = asyncio.run(handlers_watches.create_watch(world.db, world.home, {
            "target_type": "board_task", "target_id": str(ticket(world)), "_agent_id": world.scout,
            "_created_by": world.boss.clerk_id}))

    watch = _the_watch(world, answer["watch"]["id"])
    assert watch.created_by == world.boss.clerk_id
    assert (watch.allowed_actions, watch.action_budget) == (None, 2)
    assert ROOM_KEY not in watch.lineage[0]
    assert room_audit(world, ROOM_WATCH_SET) == []


# ── cancel ────────────────────────────────────────────────────────────────────

def _cancel(world, watch_id, mark=None):
    with room_turn(mark):
        return asyncio.run(handlers_watches.cancel_watch(world.db, world.home, {"watch_id": str(watch_id)}))


def test_a_rooms_watch_is_cancelled_from_the_room_and_audited(world):
    watch = a_watch(world, ticket(world), origin=world.room.id)
    settle(world.db)

    answer = _cancel(world, watch.id, live(world, world.vic))

    assert answer["success"] is True and _the_watch(world, watch.id).status == "cancelled"
    assert [(r.user_id, r.details) for r in room_audit(world, ROOM_WATCH_CANCELLED)] == [
        (world.vic.pk, {"watchId": str(watch.id)})]


@pytest.mark.parametrize("where", ["other_room", "personal"])
def test_any_other_watch_is_not_found_from_a_room_and_left_alone(world, where):
    origin = world.other_room.id if where == "other_room" else None
    watch = a_watch(world, ticket(world), origin=origin, rooms=where == "other_room")
    settle(world.db)

    answer = _cancel(world, watch.id, live(world))

    assert answer == {"success": False, "error": f"Watch {watch.id} not found"}
    assert _the_watch(world, watch.id).status == "watching"
    assert room_audit(world, ROOM_WATCH_CANCELLED) == []


def test_another_rooms_watch_is_not_found_before_any_gate_or_card(world):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    watch = a_watch(world, ticket(world), origin=world.other_room.id)
    settle(world.db)
    executor = PlatformActionExecutor(world.db, world.home)
    executor._full_autonomy = lambda: False
    handler = AsyncMock(return_value={"success": True})
    executor._handlers[CANCEL] = handler

    with room_turn(live(world)):
        answer = asyncio.run(executor.execute(CANCEL, {"watch_id": str(watch.id)}, {"driving_user_id": world.ed.pk}))

    assert answer == {"success": False, "error": f"Watch {watch.id} not found"}
    handler.assert_not_called()
    assert world.db.execute(text("SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"),
                            {"w": str(world.home)}).scalar_one() == 0
