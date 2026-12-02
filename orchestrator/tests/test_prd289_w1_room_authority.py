"""PRD-289 Wave 1 (§5.6, US-106): in a room, the gates judge the asker, and nothing stands in for a card.

* No one's instruction is a confirmation's approval in a room (``human_directed`` is false), however much the
  person may do in the workspace; outside a room an owner's or admin's instruction still is.
* The full-autonomy dial skips no confirmation card in a room, and makes no one an admin there: an admin-only
  call runs only when the asker is an owner or admin of the workspace, or a super admin.
* The asker's super-admin flag is read again when each agent's turn starts, where the role is stored.

Real Postgres and the room ``world`` (``tests/helpers_prd289_rooms.py``).
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from consumers.chatbot.service import build_tool_caller_context
from core.security.room_turn import RoomTurn, room_turn
from tests.helpers_prd289_rooms import db_session, rooms_on, world  # noqa: F401

FIXTURES = (db_session, rooms_on, world)
SUPER_ADMIN = "super_admin"


def _mark(world, asker) -> RoomTurn:
    return RoomTurn(room_id=str(world.room.id), workspace_id=str(world.home), asker_id=asker.pk, agent_id=world.scout)


def _context(world, asker, super_admin=False):
    return build_tool_caller_context(user_query="please", conversation_id=str(world.room.id), turn_id=None,
                                     driving_clerk=asker.clerk_id, prior_action=None, driving_user_id=asker.pk,
                                     system_role=SUPER_ADMIN if super_admin else None)


def test_no_instruction_is_an_approval_in_a_room(world):
    from modules.tools.discovery.platform_executor import _human_directed_admin

    outside = _human_directed_admin(world.db, world.home, _context(world, world.admin))
    with room_turn(_mark(world, world.admin)):
        in_a_room = _human_directed_admin(world.db, world.home, _context(world, world.admin))

    assert (outside, in_a_room) == (True, False)


def test_the_full_autonomy_dial_skips_no_card_in_a_room():
    from modules.tools.discovery.platform_executor import _dial_skips_the_card

    action = NS(name="platform_delete_document")
    mark = RoomTurn(room_id="5d1c2f9e-0000-4000-8000-000000000007", workspace_id="ws-1", asker_id=9, agent_id=42)
    outside = _dial_skips_the_card(action, True)
    with room_turn(mark):
        in_a_room = _dial_skips_the_card(action, True)

    assert (outside, in_a_room) == (True, False)


def _admin_for(world, asker, full_autonomy, super_admin=False, mark=True):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    executor = PlatformActionExecutor(world.db, world.home)
    with room_turn(_mark(world, asker) if mark else None):
        return executor._caller_is_admin(_context(world, asker, super_admin), full_autonomy)


@pytest.mark.parametrize("asker, super_admin, admin", [("ed", False, False), ("admin", False, True),
                                                      ("ed", True, True)],
                         ids=["an editor", "a workspace admin", "a super admin"])
def test_in_a_room_the_dial_makes_no_one_an_admin_and_the_asker_is_judged(world, asker, super_admin, admin):
    assert _admin_for(world, getattr(world, asker), full_autonomy=True, super_admin=super_admin) is admin


def test_outside_a_room_the_dial_still_makes_the_call_an_admins(world):
    assert _admin_for(world, world.ed, full_autonomy=True, mark=False) is True


# ── the super-admin flag, read again ──────────────────────────────────────────

def _plan(world, flag):
    from services.rooms.turns import AgentCall, RoomTurnPlan

    return RoomTurnPlan(workspace_id=str(world.home), room_id=str(world.room.id), message_id="m", asker_id=world.ed.pk,
                        asker_is_super_admin=flag, agents=(AgentCall(agent_id=world.scout, name="Scout"),))


@pytest.mark.parametrize("flag, stored, now", [(True, SUPER_ADMIN, True), (True, None, False), (False, SUPER_ADMIN, False)],
                         ids=["still the super admin", "no longer", "never raised from false"])
def test_the_askers_super_admin_flag_is_read_again_where_the_role_is_stored(world, monkeypatch, flag, stored, now):
    from core.auth import system_role
    from services.rooms.turns import asker_is_super_admin_now

    monkeypatch.setattr(system_role, "stores_system_role", lambda: True)
    monkeypatch.setattr(system_role, "stored_system_role", lambda db, user_id: stored)

    assert asker_is_super_admin_now(world.db, _plan(world, flag)) is now


def test_where_no_role_is_stored_the_posts_flag_stands(world, monkeypatch):
    from core.auth import system_role
    from services.rooms.turns import asker_is_super_admin_now

    monkeypatch.setattr(system_role, "stores_system_role", lambda: False)

    assert asker_is_super_admin_now(world.db, _plan(world, True)) is True
