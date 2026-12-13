"""PRD-303 US-C1: the migration's downgrade refuses, changing nothing, while any product room exists.

A product room that holds only agents has no end-user row, but the revision before this one knows no product kind
of room: its code would show the room to the workspace's people. So the refusal counts product rooms as well as
end users' memberships and messages, and it runs before any column or rule is dropped.

The statements are read with ``op`` stood in (no connection: the check is SQL, as an offline run needs); the check
itself is also run on real Postgres, inside a savepoint, against a product room that holds only an agent. Not run
locally: CI is the first run.
"""
from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_PRODUCT
from services.rooms import members
from tests.helpers_prd289_rooms import db_session, rooms_on, settle, world  # noqa: F401

FIXTURES = (db_session, rooms_on, world)
MIGRATION = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "prd303_end_users_in_rooms_20261213.py"
SET_TIMEOUT = "SET LOCAL lock_timeout = '10s';"


def _downgrade_statements() -> list:
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append)
    module.downgrade()
    return statements


def test_the_downgrade_refuses_while_any_product_room_exists_before_it_drops_anything():
    statements = _downgrade_statements()
    check = statements[1]

    assert statements[0] == SET_TIMEOUT
    assert check.startswith("DO $$") and "RAISE EXCEPTION" in check and "Nothing was changed" in check
    assert "FROM chats WHERE kind = 'room' AND room_kind = 'product'" in check
    assert "FROM chat_members WHERE end_user_record_id IS NOT NULL" in check
    assert "FROM messages WHERE author_end_user_record_id IS NOT NULL" in check
    first_drop = min(i for i, statement in enumerate(statements) if "DROP" in statement)
    assert statements.index(check) < first_drop


def test_a_product_room_of_agents_alone_stops_the_downgrade(world):
    db = world.db
    room = Chat(user_id=world.ed.pk, workspace_id=world.home, title="Agents only", kind=CHAT_KIND_ROOM,
                room_kind=ROOM_KIND_PRODUCT)
    db.add(room)
    db.flush()
    members.add_member(db, room, agent_id=world.scout, added_by_user_id=world.ed.pk)
    settle(db)
    check = _downgrade_statements()[1]

    with pytest.raises(DBAPIError, match=r"product room\(s\)"):
        with db.begin_nested():
            db.execute(text(check))
