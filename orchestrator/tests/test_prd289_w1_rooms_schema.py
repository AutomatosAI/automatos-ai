"""PRD-289 Wave 1 (US-101, §5.1): a room and its members, as the database holds them.

* ``chats.kind`` accepts ``room``; a room has a ``room_kind`` and no other chat has one. Any kind name
  is stored (a module's own kind is checked in code, never by the database).
* ``chat_members``: exactly one of a person, an agent or (PRD-303) a product's end user; a role of ``owner``,
  ``member`` or ``viewer``; at most one ACTIVE row per person, per agent and per end user, in a room, and a
  member who left may join again.
* Deleting a room deletes its members; a message keeps its row when its author or the message it
  answers is deleted.
* A personal chat and its messages are written as before: every new column stays NULL.

Real Postgres (the schema ``create_all`` built), inside a transaction rolled back at the end.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from consumers.chatbot.service import ChatService
from core.models.core import Chat, Message
from core.models.rooms import (
    CHAT_KIND_ROOM, CORE_ROOM_KINDS, MEMBER_ROLE_OWNER, MEMBER_ROLE_VIEWER, ROOM_KIND_CHANNEL, ChatMember,
)


@pytest.fixture
def world(db_session, seed_workspace):
    """A workspace, two people, an agent and a room; rolled back with ``db_session``."""
    workspace = uuid.UUID(seed_workspace())
    people = [_person(db_session) for _ in range(2)]
    agent = db_session.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
        "VALUES ('Scout', 'custom', CAST(:w AS uuid), 'active', CAST(:c AS jsonb)) RETURNING id"),
        {"w": str(workspace), "c": json.dumps({})}).scalar_one()
    room = Chat(user_id=people[0], workspace_id=workspace, title=f"room-{uuid.uuid4().hex[:8]}",
                kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL)
    db_session.add(room)
    db_session.flush()
    return SimpleNamespace(db=db_session, workspace=workspace, people=people, agent=agent, room=room)


def _person(db) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"prd289-{tag}", "e": f"prd289-{tag}@example.invalid"}).scalar_one()


def _member(world, **fields) -> ChatMember:
    row = ChatMember(chat_id=world.room.id, workspace_id=world.workspace, **fields)
    world.db.add(row)
    world.db.flush()
    return row


def _refused(world, match: str, **fields) -> None:
    with pytest.raises(IntegrityError, match=match):
        with world.db.begin_nested():
            _member(world, **fields)


def test_a_room_is_a_chat_of_kind_room_with_a_room_kind(world):
    stored = world.db.execute(text("SELECT kind, room_kind, user_id FROM chats WHERE id = :id"),
                              {"id": world.room.id}).one()
    assert tuple(stored) == ("room", "channel", world.people[0])
    assert CORE_ROOM_KINDS == ("channel", "standup")


def test_a_modules_own_room_kind_is_stored_without_a_database_list(world):
    room = Chat(user_id=world.people[0], workspace_id=world.workspace, title="module room",
                kind=CHAT_KIND_ROOM, room_kind="ent-war-room.incident")
    world.db.add(room)
    world.db.flush()
    assert world.db.execute(text("SELECT room_kind FROM chats WHERE id = :id"), {"id": room.id}).scalar() \
        == "ent-war-room.incident"


@pytest.mark.parametrize("kind, room_kind", [("room", None), ("user", "channel"), ("auto", "standup")])
def test_room_kind_is_set_on_a_room_and_on_nothing_else(world, kind, room_kind):
    with pytest.raises(IntegrityError, match="ck_chats_room_kind"):
        with world.db.begin_nested():
            world.db.add(Chat(user_id=world.people[1], workspace_id=world.workspace, title=f"t-{uuid.uuid4().hex}",
                              kind=kind, room_kind=room_kind))
            world.db.flush()


def _end_user(world) -> uuid.UUID:
    """A product's end user's consent record in the workspace (PRD-303)."""
    return world.db.execute(text(
        "INSERT INTO end_users (id, workspace_id, end_user_id) VALUES (gen_random_uuid(), CAST(:w AS uuid), :e) "
        "RETURNING id"), {"w": str(world.workspace), "e": f"eu-{uuid.uuid4().hex[:8]}"}).scalar_one()


def test_a_member_is_exactly_one_person_one_agent_or_one_end_user(world):
    """PRD-303 US-C1 changed this rule on purpose: one of three, where it was one of two."""
    assert _member(world, user_id=world.people[0], role=MEMBER_ROLE_OWNER).role == "owner"
    assert _member(world, agent_id=world.agent).role == "member"  # the default role
    record = _end_user(world)
    assert _member(world, end_user_record_id=record, display_name="Seán").display_name == "Seán"
    _refused(world, "ck_chat_members_one_member", user_id=world.people[1], agent_id=world.agent)
    _refused(world, "ck_chat_members_one_member", user_id=world.people[1], end_user_record_id=_end_user(world))
    _refused(world, "ck_chat_members_one_member", agent_id=world.agent, end_user_record_id=_end_user(world))
    _refused(world, "ck_chat_members_one_member")
    _refused(world, "uq_chat_members_active_end_user", end_user_record_id=record)


def test_a_members_role_is_owner_member_or_viewer(world):
    assert _member(world, user_id=world.people[1], role=MEMBER_ROLE_VIEWER).role == "viewer"
    _refused(world, "ck_chat_members_role", agent_id=world.agent, role="admin")


def test_one_active_row_per_person_and_per_agent_and_a_member_who_left_may_join_again(world):
    first = _member(world, user_id=world.people[1])
    _member(world, agent_id=world.agent)
    _refused(world, "uq_chat_members_active_person", user_id=world.people[1])
    _refused(world, "uq_chat_members_active_agent", agent_id=world.agent)

    world.db.execute(text("UPDATE chat_members SET left_at = now() WHERE id = :id"), {"id": first.id})
    again = _member(world, user_id=world.people[1], added_by_user_id=world.people[0])

    assert again.id != first.id
    rows = world.db.execute(text("SELECT count(*) FILTER (WHERE left_at IS NULL), count(*) FROM chat_members "
                                 "WHERE chat_id = :c AND user_id = :u"),
                            {"c": world.room.id, "u": world.people[1]}).one()
    assert tuple(rows) == (1, 2)


def test_deleting_a_room_deletes_its_members(world):
    _member(world, user_id=world.people[0], role=MEMBER_ROLE_OWNER)
    _member(world, agent_id=world.agent)
    room_id = world.room.id  # read before the row is deleted: an expired object cannot load it after

    world.db.execute(text("DELETE FROM chats WHERE id = :id"), {"id": room_id})

    assert world.db.execute(text("SELECT count(*) FROM chat_members WHERE chat_id = :id"),
                            {"id": room_id}).scalar() == 0


def test_a_message_outlives_its_author_and_the_message_it_answers(world):
    asked = Message(chat_id=world.room.id, workspace_id=world.workspace, role="user",
                    parts=[{"type": "text", "text": "who is on call?"}], author_user_id=world.people[1])
    world.db.add(asked)
    world.db.flush()
    answer = Message(chat_id=world.room.id, workspace_id=world.workspace, role="assistant",
                     parts=[{"type": "text", "text": "I am"}], author_agent_id=world.agent,
                     reply_to_message_id=asked.id, mentions=[{"type": "user", "id": world.people[1]}])
    world.db.add(answer)
    world.db.flush()

    world.db.execute(text("DELETE FROM messages WHERE id = :id"), {"id": asked.id})
    world.db.execute(text("DELETE FROM agents WHERE id = :id"), {"id": world.agent})

    row = world.db.execute(text("SELECT author_agent_id, reply_to_message_id, mentions FROM messages WHERE id = :id"),
                           {"id": answer.id}).one()
    assert (row.author_agent_id, row.reply_to_message_id) == (None, None)
    assert row.mentions == [{"type": "user", "id": world.people[1]}]


def test_an_end_users_message_outlives_their_record_and_their_membership_does_not(world):
    """PRD-303: the author reference is set to null when the consent record goes; the membership goes with it."""
    record = _end_user(world)
    _member(world, end_user_record_id=record, display_name="Zoë")
    said = Message(chat_id=world.room.id, workspace_id=world.workspace, role="user",
                   parts=[{"type": "removed"}], author_end_user_record_id=record)
    world.db.add(said)
    world.db.flush()

    world.db.execute(text("DELETE FROM end_users WHERE id = CAST(:id AS uuid)"), {"id": str(record)})

    assert world.db.execute(text("SELECT author_end_user_record_id FROM messages WHERE id = :id"),
                            {"id": said.id}).scalar() is None
    assert world.db.execute(text("SELECT count(*) FROM chat_members WHERE end_user_record_id = CAST(:id AS uuid)"),
                            {"id": str(record)}).scalar() == 0


def test_a_personal_chat_and_its_messages_are_written_as_before(world):
    chats = ChatService(world.db)
    chat = chats.create_chat(user_id=world.people[1], title=f"personal-{uuid.uuid4().hex[:8]}",
                             workspace_id=world.workspace)
    chats.save_message(chat_id=str(chat.id), role="user", parts=[{"type": "text", "text": "hi"}],
                       workspace_id=str(world.workspace))

    row = world.db.execute(text(
        "SELECT c.kind, c.room_kind, m.author_user_id, m.author_agent_id, m.mentions, m.reply_to_message_id "
        "FROM chats c JOIN messages m ON m.chat_id = c.id WHERE c.id = :id"), {"id": chat.id}).one()
    assert tuple(row) == ("user", None, None, None, None, None)
    assert world.db.execute(text("SELECT count(*) FROM chat_members WHERE chat_id = :id"),
                            {"id": chat.id}).scalar() == 0
