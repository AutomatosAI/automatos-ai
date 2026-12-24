"""PRD-289 Wave 1 (§5.11, US-109): a workspace's export and purge carry its rooms.

No code changed for this: both paths find their tables by the ``workspace_id`` column
(``services.workspace_purge._discover_scoped_tables``) and read or delete every column of them, and
``chat_members`` and the new ``messages`` columns came with Wave 1's schema. These tests are the guards
that keep it so:

* the GDPR workspace export (``gdpr_service._export_sql_tables``) carries every ``chat_members`` row with
  its person or agent, role, who added them and when they left; a room message carries
  ``author_user_id``, ``author_agent_id``, ``mentions`` and ``reply_to_message_id``; a room carries
  ``kind`` and ``room_kind``;
* the workspace move (PRD-273) plans ``chat_members`` and the new ``messages`` columns with nothing
  dropped;
* the purge (``workspace_purge._delete_rows``) deletes the workspace's ``chat_members`` rows, its rooms
  and their messages.

There is no export of one person's data (``api/gdpr.py`` exports a workspace, for its admin), so no
export has to leave other people's room messages out.

Real Postgres, inside a transaction rolled back at the end. Not run locally: CI is the first run.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, ROOM_KIND_CHANNEL
from services import gdpr_service, workspace_purge
from services.rooms import members
from services.rooms.messages import save_room_message
from services.workspace_move.rows import plan_table
from services.workspace_move.schema import read_schema
from services.workspace_move.table_map import TABLE_RULES

MEMBER_COLUMNS = {"id", "chat_id", "workspace_id", "user_id", "agent_id", "role", "added_by_user_id",
                  "created_at", "left_at"}
MESSAGE_COLUMNS = {"author_user_id", "author_agent_id", "mentions", "reply_to_message_id"}
ROOM_TABLES = ("chats", "messages", "chat_members")


def _person(db) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"prd289x-{tag}", "e": f"prd289x-{tag}@example.invalid"}).scalar_one()


def _say(words):
    return [{"type": "text", "text": words}]


@pytest.fixture
def world(db_session, seed_workspace):
    """A room with two people and an agent (one person has left), a mention and a reply."""
    db = db_session
    workspace = uuid.UUID(seed_workspace())
    ana, ben = _person(db), _person(db)
    agent = db.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
                            "VALUES ('Scout', 'custom', CAST(:w AS uuid), 'active', CAST('{}' AS jsonb)) RETURNING id"),
                       {"w": str(workspace)}).scalar_one()
    room = Chat(user_id=ana, workspace_id=workspace, title=f"room-{uuid.uuid4().hex[:8]}",
                kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL)
    db.add(room)
    db.flush()
    members.add_member(db, room, user_id=ana, role=MEMBER_ROLE_OWNER)
    members.add_member(db, room, user_id=ben, added_by_user_id=ana)
    members.add_member(db, room, agent_id=agent, added_by_user_id=ana)
    members.mark_left(db, room.id, user_id=ben)
    asked = save_room_message(db, room, _say("can you check it"), author_user_id=ana,
                              mentions=[{"type": "agent", "id": agent}])
    answer = save_room_message(db, room, _say("checked"), author_agent_id=agent, reply_to_message_id=asked.id)
    db.flush()
    return NS(db=db, workspace=workspace, ana=ana, ben=ben, agent=agent, room=room, asked=asked, answer=answer)


# --------------------------------------------------------------------------- the GDPR export


def test_the_workspace_export_carries_the_rooms_members(world):
    exported, _ = gdpr_service._export_sql_tables(world.db, world.workspace)

    rows = [row for row in exported["chat_members"] if row["chat_id"] == world.room.id]
    assert all(MEMBER_COLUMNS <= set(row) for row in rows)
    found = {(row["user_id"], row["agent_id"]): row for row in rows}
    assert set(found) == {(world.ana, None), (world.ben, None), (None, world.agent)}
    assert found[(world.ana, None)]["role"] == MEMBER_ROLE_OWNER
    assert found[(world.ben, None)]["added_by_user_id"] == world.ana
    assert found[(world.ben, None)]["left_at"] is not None
    assert found[(None, world.agent)]["left_at"] is None


def test_the_workspace_export_carries_a_room_messages_author_mentions_and_reply(world):
    exported, _ = gdpr_service._export_sql_tables(world.db, world.workspace)

    messages = {row["id"]: row for row in exported["messages"] if row["chat_id"] == world.room.id}
    assert all(MESSAGE_COLUMNS <= set(row) for row in messages.values())
    asked, answer = messages[world.asked.id], messages[world.answer.id]
    assert (asked["author_user_id"], asked["author_agent_id"]) == (world.ana, None)
    assert asked["mentions"] == [{"type": "agent", "id": world.agent}]
    assert (answer["author_user_id"], answer["author_agent_id"]) == (None, world.agent)
    assert answer["reply_to_message_id"] == world.asked.id
    [room] = [row for row in exported["chats"] if row["id"] == world.room.id]
    assert (room["kind"], room["room_kind"]) == (CHAT_KIND_ROOM, ROOM_KIND_CHANNEL)


# --------------------------------------------------------------------------- the workspace move


@pytest.mark.parametrize("table, columns", [("chat_members", MEMBER_COLUMNS), ("messages", MESSAGE_COLUMNS),
                                            ("chats", {"kind", "room_kind"})])
def test_the_workspace_move_keeps_every_room_column(db_session, table, columns):
    plan, why_not = plan_table(read_schema(db_session), TABLE_RULES[table])

    assert why_not is None and plan.scoped
    assert columns <= {info.name for info in plan.kept}
    assert columns.isdisjoint(plan.dropped)


# --------------------------------------------------------------------------- the purge


def test_the_purge_finds_chat_members_by_its_workspace(db_session):
    assert set(ROOM_TABLES) <= set(workspace_purge._discover_scoped_tables(db_session))


def _in_the_room(db, table, room_id) -> int:
    column = "id" if table == "chats" else "chat_id"
    return db.execute(text(f'SELECT count(*) FROM "{table}" WHERE {column} = :c'), {"c": room_id}).scalar()  # noqa: S608


def test_the_purge_deletes_the_rooms_members_and_messages(world):
    room_id = world.room.id  # read before the purge deletes the row: an expired object cannot load it after
    assert [_in_the_room(world.db, table, room_id) for table in ROOM_TABLES] == [1, 2, 3]

    counts = workspace_purge._delete_rows(world.db, world.workspace)

    # Tables go alphabetically: the agent's membership goes with ``agents`` (its cascade) before
    # ``chat_members`` is reached, so the table's own count is not the room's; what is left is the point.
    assert all(counts.get(table, 0) >= 0 for table in ROOM_TABLES), counts
    assert [_in_the_room(world.db, table, room_id) for table in ROOM_TABLES] == [0, 0, 0]
    for table in ROOM_TABLES:
        left = world.db.execute(text(f'SELECT count(*) FROM "{table}" WHERE workspace_id = :w'),  # noqa: S608
                                {"w": world.workspace}).scalar()
        assert left == 0, table
    assert world.db.execute(text("SELECT count(*) FROM chat_members WHERE chat_id = :c"), {"c": room_id}).scalar() == 0
