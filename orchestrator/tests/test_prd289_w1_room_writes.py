"""PRD-289 Wave 1 (§5.1, §5.3): the seams the room routes, turns and events build on.

``services.rooms.members``:
* reads answer active memberships only, oldest first; a member who left is not one;
* ``add_member`` adds one person or one agent to a room, in the room's workspace; it refuses a chat that
  is not a room, both or neither member, an unknown role, a second active row, and a person or agent
  that does not exist, and the caller's transaction stays usable after a refusal;
* ``mark_left`` marks the active row left and answers it; None when there is none.

``services.rooms.messages.save_room_message``, the one write path for a room message:
* a person's message is saved with ``author_user_id`` and role ``user``, an agent's with
  ``author_agent_id`` and role ``assistant``, with its mentions, the message it answers, its source and
  a preset id, through ``ChatService.save_message`` (the room's ``updated_at`` moves);
* it refuses, writing nothing, a chat that is not a room, more or fewer than one author (of three since
  PRD-303), malformed mentions and
  a reply to a message of another chat;
* a personal chat's messages, written before and after, keep every room column NULL.

Real Postgres (the schema ``create_all`` built), inside a transaction rolled back at the end.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from consumers.chatbot.service import ChatService
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, ROOM_KIND_STANDUP
from services.rooms import members
from services.rooms.messages import RoomMessageRefused, checked_mentions, save_room_message
from tests.helpers_prd289_rooms import stagger

HELLO = [{"type": "text", "text": "standup in five"}]


def _person(db) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"prd289-{tag}", "e": f"prd289-{tag}@example.invalid"}).scalar_one()


@pytest.fixture
def world(db_session, seed_workspace):
    db = db_session
    workspace = uuid.UUID(seed_workspace())
    owner, colleague = _person(db), _person(db)
    agent = db.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
        "VALUES ('Scout', 'custom', CAST(:w AS uuid), 'active', CAST(:c AS jsonb)) RETURNING id"),
        {"w": str(workspace), "c": json.dumps({})}).scalar_one()
    room = Chat(user_id=owner, workspace_id=workspace, title=f"room-{uuid.uuid4().hex[:8]}", kind=CHAT_KIND_ROOM,
                room_kind=ROOM_KIND_STANDUP, updated_at=datetime.utcnow() - timedelta(days=1))
    personal = Chat(user_id=owner, workspace_id=workspace, title=f"personal-{uuid.uuid4().hex[:8]}")
    db.add_all([room, personal])
    db.flush()
    # end_user: a consent record id; the authors test refuses before anything is written, so no row is needed.
    return NS(db=db, workspace=workspace, owner=owner, colleague=colleague, agent=agent, room=room, personal=personal,
              end_user=uuid.uuid4())


def _room_columns(db, message_id):
    return db.execute(text("SELECT role, author_user_id, author_agent_id, mentions, reply_to_message_id, source, "
                           "workspace_id, chat_id FROM messages WHERE id = :id"), {"id": message_id}).one()


def _count(db, chat_id) -> int:
    return db.execute(text("SELECT count(*) FROM messages WHERE chat_id = :c"), {"c": chat_id}).scalar_one()


# --------------------------------------------------------------------------- members


def test_members_are_added_read_and_left(world):
    owner = members.add_member(world.db, world.room, user_id=world.owner, role=MEMBER_ROLE_OWNER)
    agent = members.add_member(world.db, world.room, agent_id=world.agent, added_by_user_id=world.owner)
    colleague = members.add_member(world.db, world.room, user_id=world.colleague)
    stagger(world.db, [owner, agent, colleague])  # one after another: "oldest first" never rests on a tie

    assert (owner.workspace_id, owner.chat_id, owner.role) == (world.workspace, world.room.id, "owner")
    assert (agent.agent_id, agent.user_id, agent.role, agent.added_by_user_id) == (world.agent, None, "member", world.owner)
    assert [m.id for m in members.active_members(world.db, world.room.id)] == [owner.id, agent.id, colleague.id]
    assert members.person_membership(world.db, world.room.id, world.colleague).id == colleague.id
    assert members.agent_membership(world.db, world.room.id, world.agent).id == agent.id

    left = members.mark_left(world.db, world.room.id, user_id=world.colleague)

    assert left.id == colleague.id and left.left_at is not None
    assert not members.is_active_person(world.db, world.room.id, world.colleague)
    assert members.mark_left(world.db, world.room.id, user_id=world.colleague) is None
    assert [m.id for m in members.active_members(world.db, world.room.id)] == [owner.id, agent.id]
    again = members.add_member(world.db, world.room, user_id=world.colleague)
    assert again.id != colleague.id and members.is_active_person(world.db, world.room.id, world.colleague)


@pytest.mark.parametrize("fields, reason", [
    ({"user_id": 1, "agent_id": 1}, members.ONE_MEMBER),
    ({}, members.ONE_MEMBER),
    ({"user_id": "colleague", "role": "admin"}, members.UNKNOWN_ROLE),
])
def test_add_member_refuses_what_the_table_refuses(world, fields, reason):
    named = {key: (world.colleague if value == "colleague" else value) for key, value in fields.items()}
    with pytest.raises(members.MemberRefused, match=reason.split(":")[0]):
        members.add_member(world.db, world.room, **named)


def test_only_a_room_has_members(world):
    with pytest.raises(members.MemberRefused, match=members.NOT_A_ROOM):
        members.add_member(world.db, world.personal, user_id=world.owner)


def test_a_second_active_row_or_a_missing_person_is_refused_and_the_transaction_goes_on(world):
    members.add_member(world.db, world.room, user_id=world.colleague)

    with pytest.raises(members.MemberRefused, match=members.ALREADY_A_MEMBER):
        members.add_member(world.db, world.room, user_id=world.colleague)
    with pytest.raises(members.MemberRefused, match=members.NO_SUCH_MEMBER):
        members.add_member(world.db, world.room, user_id=2_000_000_000)

    assert members.add_member(world.db, world.room, agent_id=world.agent).agent_id == world.agent
    assert len(members.active_members(world.db, world.room.id)) == 2


# --------------------------------------------------------------------------- the write path


def test_a_persons_message_is_saved_with_its_author_and_mentions(world):
    before = world.room.updated_at

    saved = save_room_message(world.db, world.room, HELLO, author_user_id=world.colleague,
                              mentions=[{"type": "agent", "id": world.agent}, {"type": "user", "id": world.owner}])

    row = _room_columns(world.db, saved.id)
    assert (row.role, row.author_user_id, row.author_agent_id) == ("user", world.colleague, None)
    assert row.mentions == [{"type": "agent", "id": world.agent}, {"type": "user", "id": world.owner}]
    assert (str(row.workspace_id), str(row.chat_id), row.reply_to_message_id) == (
        str(world.workspace), str(world.room.id), None)
    room_updated = world.db.execute(text("SELECT updated_at FROM chats WHERE id = :id"), {"id": world.room.id}).scalar()
    assert room_updated > before


def test_an_agents_reply_names_the_message_it_answers_under_a_preset_id(world):
    asked = save_room_message(world.db, world.room, HELLO, author_user_id=world.owner,
                              mentions=[{"type": "agent", "id": world.agent}])
    reply_id = uuid.uuid4()
    source = {"origin": "scheduled_task", "label": "Auto · background"}

    reply = save_room_message(world.db, world.room, [{"type": "text", "text": "on it"}], author_agent_id=world.agent,
                              reply_to_message_id=str(asked.id), message_id=reply_id, source=source)

    assert reply.id == reply_id
    row = _room_columns(world.db, reply_id)
    assert (row.role, row.author_user_id, row.author_agent_id) == ("assistant", None, world.agent)
    assert (str(row.reply_to_message_id), row.mentions, row.source) == (str(asked.id), None, source)


# PRD-303 US-C1 changed this rule on purpose: one author of three (a person, an agent, an end user).
@pytest.mark.parametrize("authors", [
    {}, {"author_user_id": "owner", "author_agent_id": "agent"},
    {"author_user_id": "owner", "author_end_user_record_id": "end_user"},
    {"author_agent_id": "agent", "author_end_user_record_id": "end_user"},
    {"author_user_id": "owner", "author_agent_id": "agent", "author_end_user_record_id": "end_user"},
], ids=["no author", "a person and an agent", "a person and an end user", "an agent and an end user", "all three"])
def test_one_author_exactly(world, authors):
    named = {key: getattr(world, value) for key, value in authors.items()}
    with pytest.raises(RoomMessageRefused):
        save_room_message(world.db, world.room, HELLO, **named)
    assert _count(world.db, world.room.id) == 0


@pytest.mark.parametrize("mentions", [
    "@scout", {"type": "agent", "id": 1}, [{"type": "team", "id": 1}], [{"type": "agent", "id": "1"}],
    [{"type": "agent", "id": True}], [{"type": "user", "id": 0}], ["agent:1"],
    [{"type": "end_user", "id": 7}], [{"type": "end_user", "id": "sam"}],
])
def test_malformed_mentions_are_refused_and_nothing_is_written(world, mentions):
    with pytest.raises(RoomMessageRefused):
        save_room_message(world.db, world.room, HELLO, author_user_id=world.owner, mentions=mentions)
    assert _count(world.db, world.room.id) == 0


def test_mentions_are_kept_in_order_without_extra_keys():
    assert checked_mentions(None) is None and checked_mentions([]) is None
    assert checked_mentions([{"type": "user", "id": 4, "name": "Ana"}, {"type": "agent", "id": 2}]) == [
        {"type": "user", "id": 4}, {"type": "agent", "id": 2}]


def test_a_reply_to_a_message_of_another_chat_is_refused(world):
    elsewhere = ChatService(world.db).save_message(chat_id=str(world.personal.id), role="user", parts=HELLO,
                                                   workspace_id=str(world.workspace))
    for answered in (elsewhere.id, uuid.uuid4(), "not-an-id"):
        with pytest.raises(RoomMessageRefused):
            save_room_message(world.db, world.room, HELLO, author_user_id=world.owner, reply_to_message_id=answered)
    assert _count(world.db, world.room.id) == 0


def test_a_personal_chat_is_refused_and_its_rows_keep_every_room_column_null(world):
    chats = ChatService(world.db)
    first = chats.save_message(chat_id=str(world.personal.id), role="user", parts=HELLO, workspace_id=str(world.workspace))

    with pytest.raises(RoomMessageRefused):
        save_room_message(world.db, world.personal, HELLO, author_user_id=world.owner)
    save_room_message(world.db, world.room, HELLO, author_user_id=world.owner, mentions=[{"type": "user", "id": world.owner}])
    second = chats.save_message(chat_id=str(world.personal.id), role="assistant", parts=HELLO,
                                workspace_id=str(world.workspace))

    assert _count(world.db, world.personal.id) == 2
    for message_id in (first.id, second.id):
        row = _room_columns(world.db, message_id)
        assert (row.author_user_id, row.author_agent_id, row.mentions, row.reply_to_message_id) == (None, None, None, None)
