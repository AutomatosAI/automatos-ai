"""PRD-289 Wave 1 (US-102, §5.2): who may open a room (``services.rooms.access.room_for_member``).

A room is open to a person with an active ``chat_members`` row who is still active in the room's
workspace, read through the permission gate's own lanes. Everyone else is told it does not exist:
404 "Room not found", never 403. Proven for: an active member (Clerk and paired-device lanes, the local
edition's operator with no member row), a member who left, a person in the workspace who is no member,
a member no longer active in the workspace, a server key, a widget key and a widget turn, a chat that
is not a room, another workspace's room, an id that is no id.

Real Postgres (the schema ``create_all`` built), inside a transaction rolled back at the end.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace as NS

import pytest
from fastapi import HTTPException
from sqlalchemy import text

from api.widgets.auth import WidgetAuthContext
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, MEMBER_ROLE_VIEWER, ROOM_KIND_CHANNEL
from core.security.surface import WIDGET, turn_surface
from services.rooms import members
from services.rooms.access import ROOM_NOT_FOUND, RoomAccess, room_for_member


def _person(db, clerk_user_id=None) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text(
        "INSERT INTO users (username, email, clerk_user_id, is_active) VALUES (:u, :e, :c, true) RETURNING id"),
        {"u": f"prd289-{tag}", "e": f"prd289-{tag}@example.invalid", "c": clerk_user_id}).scalar_one()


def _in_workspace(db, workspace, user_id, role="editor", active=True) -> None:
    db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                    "VALUES (CAST(:w AS uuid), :u, :r, :a)"), {"w": str(workspace), "u": user_id, "r": role, "a": active})


def _room(db, workspace, creator) -> Chat:
    room = Chat(user_id=creator, workspace_id=workspace, title=f"room-{uuid.uuid4().hex[:8]}",
                kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL)
    db.add(room)
    db.flush()
    return room


def _device(workspace, user_id) -> NS:
    """A paired device's context: its person by ``users.id`` (core.auth.device)."""
    return NS(workspace_id=workspace, user=NS(id=user_id, system_role="user", clerk_user_id=None),
              auth_type="device")


@pytest.fixture
def world(db_session, seed_workspace):
    """Two workspaces; in the first a room with an owner, a viewer, a member who left, a member no longer
    active in the workspace and an agent, a workspace member in no room, and a personal chat."""
    db = db_session
    home, away = uuid.UUID(seed_workspace()), uuid.UUID(seed_workspace())
    clerk_id = f"user_prd289_{uuid.uuid4().hex[:12]}"
    w = NS(db=db, home=home, away=away, clerk_id=clerk_id, owner=_person(db, clerk_id), viewer=_person(db),
           left=_person(db), departed=_person(db), outsider=_person(db), operator=_person(db))
    for person in (w.owner, w.viewer, w.left, w.outsider):
        _in_workspace(db, home, person)
    _in_workspace(db, home, w.departed, active=False)
    w.agent = db.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
        "VALUES ('Scout', 'custom', CAST(:w AS uuid), 'active', CAST(:c AS jsonb)) RETURNING id"),
        {"w": str(home), "c": json.dumps({})}).scalar_one()
    w.room = _room(db, home, w.owner)
    members.add_member(db, w.room, user_id=w.owner, role=MEMBER_ROLE_OWNER)
    members.add_member(db, w.room, user_id=w.viewer, role=MEMBER_ROLE_VIEWER, added_by_user_id=w.owner)
    members.add_member(db, w.room, user_id=w.left)
    members.add_member(db, w.room, user_id=w.departed)
    members.add_member(db, w.room, user_id=w.operator)
    members.add_member(db, w.room, agent_id=w.agent)
    members.mark_left(db, w.room.id, user_id=w.left)
    _in_workspace(db, away, w.owner)
    w.away_room = _room(db, away, w.owner)
    members.add_member(db, w.away_room, user_id=w.owner, role=MEMBER_ROLE_OWNER)
    w.personal = Chat(user_id=w.owner, workspace_id=home, title=f"personal-{uuid.uuid4().hex[:8]}")
    db.add(w.personal)
    db.flush()
    return w


def _not_found(world, ctx, chat_id) -> None:
    with pytest.raises(HTTPException) as refused:
        room_for_member(world.db, ctx, chat_id)
    assert (refused.value.status_code, refused.value.detail) == (404, ROOM_NOT_FOUND)


# --------------------------------------------------------------------------- open


def test_an_active_member_opens_the_room_with_their_membership(world):
    opened = room_for_member(world.db, _device(world.home, world.viewer), world.room.id)
    assert isinstance(opened, RoomAccess)
    assert opened.room.id == world.room.id
    assert (opened.member.user_id, opened.member.role, opened.member.left_at) == (world.viewer, "viewer", None)


def test_the_clerk_lane_opens_it_by_the_persons_clerk_id(world):
    ctx = NS(workspace_id=world.home, auth_type="clerk",
             user=NS(id=world.clerk_id, clerk_user_id=world.clerk_id, system_role="user", email=None, raw_claims={}))
    opened = room_for_member(world.db, ctx, str(world.room.id))
    assert (opened.member.user_id, opened.member.role) == (world.owner, "owner")


def test_the_local_operator_opens_it_with_no_workspace_member_row(world):
    ctx = NS(workspace_id=world.home, auth_type="anonymous",
             user=NS(id=world.operator, system_role="super_admin", clerk_user_id=None))
    assert room_for_member(world.db, ctx, world.room.id).member.user_id == world.operator


# --------------------------------------------------------------------------- refused, as not found


def test_a_member_who_left_is_told_it_does_not_exist(world):
    _not_found(world, _device(world.home, world.left), world.room.id)


def test_a_workspace_member_in_no_room_is_told_it_does_not_exist(world):
    _not_found(world, _device(world.home, world.outsider), world.room.id)


def test_a_member_no_longer_active_in_the_workspace_is_told_it_does_not_exist(world):
    assert members.is_active_person(world.db, world.room.id, world.departed)  # still on the room's list
    _not_found(world, _device(world.home, world.departed), world.room.id)


def test_a_server_key_is_told_it_does_not_exist(world):
    key = NS(workspace_id=world.home, auth_type="sdk_key", api_key_id=str(uuid.uuid4()),
             user=NS(id=f"sdk:{uuid.uuid4()}", role="service", system_role="service"))
    _not_found(world, key, world.room.id)


def test_a_widget_key_is_told_it_does_not_exist(world):
    _not_found(world, WidgetAuthContext(workspace_id=world.home, api_key_id=uuid.uuid4(), permissions=["chat"]),
               world.room.id)


def test_a_widget_turn_is_told_it_does_not_exist_even_with_a_members_context(world):
    with turn_surface(WIDGET, scopes=("chat",)):
        _not_found(world, _device(world.home, world.owner), world.room.id)


def test_a_chat_that_is_not_a_room_is_not_found(world):
    _not_found(world, _device(world.home, world.owner), world.personal.id)


def test_another_workspaces_room_is_not_found_from_this_workspace(world):
    _not_found(world, _device(world.home, world.owner), world.away_room.id)
    assert room_for_member(world.db, _device(world.away, world.owner), world.away_room.id).room.id == world.away_room.id


def test_an_id_that_is_no_id_or_no_room_is_not_found(world):
    for chat_id in ("not-a-uuid", uuid.uuid4(), None):
        _not_found(world, _device(world.home, world.owner), chat_id)


def test_an_agent_is_a_member_but_never_a_caller(world):
    assert members.is_active_agent(world.db, world.room.id, world.agent)
    assert {m.agent_id for m in members.active_members(world.db, world.room.id) if m.agent_id} == {world.agent}
