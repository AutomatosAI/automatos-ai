"""PRD-289 Wave 1 (§5.11, US-109): a room's reply is reported by the room's members, not its creator.

``services.content_reports.targets`` found a reportable message by ``chats.user_id`` (the reporter's
own chat) or a public chat. A room's ``user_id`` is its creator, so the creator alone could report a
room reply, even after leaving, and no other member could. Now:

* any person with an ACTIVE membership of the room may report an assistant reply in it;
* nobody else may: a person who left (its creator included), a person never in it, a server key;
  each is answered as for a message that does not exist (``None``, which the route maps to one 404);
* a room's ``visibility`` never opens it;
* a personal chat's rule is unchanged: the owner's own, any member's public chat, never someone
  else's private one; a person's own message is never reportable.

"Still active in the workspace" is the route's gate (``REPORT_PERMISSION`` is the rooms' own
``ACTIVE_IN_WORKSPACE``), proven here as the same permission.

Real Postgres, inside a transaction rolled back at the end. Not run locally: CI is the first run.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.models.core import Chat, Message
from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, ROOM_KIND_CHANNEL
from services.content_reports.reporter import Reporter
from services.content_reports.targets import message_excerpt
from services.rooms import members
from services.rooms.messages import save_room_message

REPLY = "Here is the summary the agent wrote for the room."


def _person(db) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"prd289c-{tag}", "e": f"prd289c-{tag}@example.invalid"}).scalar_one()


def _say(words):
    return [{"type": "text", "text": words}]


@pytest.fixture
def world(db_session, seed_workspace):
    """Ana made a public-looking room with Ben and an agent, then left it; Cy was never in it. Each
    person also has a personal chat with an Auto reply."""
    db = db_session
    workspace = uuid.UUID(seed_workspace())
    ana, ben, cy = _person(db), _person(db), _person(db)
    agent = db.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
                            "VALUES ('Scout', 'custom', CAST(:w AS uuid), 'active', CAST('{}' AS jsonb)) RETURNING id"),
                       {"w": str(workspace)}).scalar_one()
    room = Chat(user_id=ana, workspace_id=workspace, title=f"room-{uuid.uuid4().hex[:8]}", visibility="public",
                kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL)
    db.add(room)
    db.flush()
    members.add_member(db, room, user_id=ana, role=MEMBER_ROLE_OWNER)
    members.add_member(db, room, user_id=ben)
    members.add_member(db, room, agent_id=agent)
    asked = save_room_message(db, room, _say("summarise it"), author_user_id=ben)
    reply = save_room_message(db, room, _say(REPLY), author_agent_id=agent)
    members.mark_left(db, room.id, user_id=ana)
    personal = {who: _personal_reply(db, workspace, who) for who in (ana, ben)}
    public = _personal_reply(db, workspace, cy, visibility="public")
    db.flush()
    return NS(db=db, workspace=workspace, ana=ana, ben=ben, cy=cy, room=room, asked=asked, reply=reply,
              personal=personal, public=public)


def _personal_reply(db, workspace, owner, visibility="private"):
    chat = Chat(user_id=owner, workspace_id=workspace, title="Launch", visibility=visibility, kind="user")
    db.add(chat)
    db.flush()
    message = Message(id=uuid.uuid4(), chat_id=chat.id, workspace_id=workspace, role="assistant",
                      parts=_say("Auto says hi"))
    db.add(message)
    db.flush()
    return str(message.id)


def _excerpt(world, reporter, message_id):
    return message_excerpt(world.db, workspace_id=world.workspace, reporter=reporter, message_id=str(message_id))


def _person_reporter(pk):
    return Reporter(pk=pk)


# --------------------------------------------------------------------------- a room


def test_an_active_member_may_report_a_rooms_reply(world):
    assert _excerpt(world, _person_reporter(world.ben), world.reply.id) == REPLY


@pytest.mark.parametrize("who", ["ana", "cy"])
def test_a_person_not_active_in_the_room_finds_no_such_message(world, who):
    """Ana created the room and left; Cy was never in it. The room's public visibility opens nothing."""
    assert _excerpt(world, _person_reporter(getattr(world, who)), world.reply.id) is None


def test_a_server_key_never_reports_a_rooms_reply(world):
    key = Reporter(pk=world.ben, api_key_id=str(uuid.uuid4()))
    assert _excerpt(world, key, world.reply.id) is None


def test_a_persons_own_words_in_a_room_are_never_reportable(world):
    assert _excerpt(world, _person_reporter(world.ben), world.asked.id) is None


def test_a_member_who_rejoins_may_report_again(world):
    members.add_member(world.db, world.room, user_id=world.ana)
    assert _excerpt(world, _person_reporter(world.ana), world.reply.id) == REPLY


def test_the_routes_gate_is_the_rooms_own_active_in_the_workspace():
    from api.content_reports import REPORT_PERMISSION
    from services.rooms.access import ACTIVE_IN_WORKSPACE

    assert REPORT_PERMISSION == ACTIVE_IN_WORKSPACE


# --------------------------------------------------------------------------- a personal chat, unchanged


def test_a_personal_chats_rule_is_unchanged(world):
    ana, ben, cy = (_person_reporter(pk) for pk in (world.ana, world.ben, world.cy))

    assert _excerpt(world, ana, world.personal[world.ana]) == "Auto says hi"
    assert _excerpt(world, ben, world.personal[world.ana]) is None
    assert _excerpt(world, ana, world.public) == "Auto says hi"
    assert _excerpt(world, cy, world.public) == "Auto says hi"
