"""PRD-303 US-C1: the migration's indexes are built outside its transaction, and its downgrade refuses, changing
nothing, while any product room exists.

The upgrade's transaction holds ACCESS EXCLUSIVE on ``chat_members`` from its ``ADD COLUMN``, so no statement in it
reads a table: chat_members' two indexes, the unique one included, are built ``CONCURRENTLY`` in the autocommit
block, as the message index is, each ``IF NOT EXISTS`` (a database ``create_all`` built keeps its own) after an
INVALID leftover of a failed build is dropped.

A product room that holds only agents has no end-user row, but the revision before this one knows no product kind
of room: its code would show the room to the workspace's people. So the refusal counts product rooms as well as
end users' memberships and messages, and it runs before any column or rule is dropped.

The statements are read with ``op`` stood in (no connection: the check is SQL, as an offline run needs); the check
itself is also run on real Postgres, inside a savepoint, against a product room that holds only an agent. Not run
locally: CI is the first run.
"""
from __future__ import annotations

import importlib.util
import re
import uuid
from contextlib import contextmanager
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


BEGIN_AUTOCOMMIT, END_AUTOCOMMIT = "<autocommit>", "</autocommit>"
MEMBER_INDEXES = {
    "uq_chat_members_active_end_user": "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uq_chat_members_active_end_user "
                                       "ON chat_members (chat_id, end_user_record_id) "
                                       "WHERE left_at IS NULL AND end_user_record_id IS NOT NULL;",
    "ix_chat_members_end_user": "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_chat_members_end_user "
                                "ON chat_members (end_user_record_id) WHERE end_user_record_id IS NOT NULL;",
}


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _downgrade_statements() -> list:
    module = _module()
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append)
    module.downgrade()
    return statements


def _upgrade_statements(invalid: bool = False) -> list:
    """What the upgrade sends, with markers around its autocommit block; ``invalid``: every index it asks about is
    an INVALID leftover of a failed concurrent build."""
    module = _module()
    statements: list = []

    @contextmanager
    def _autocommit():
        statements.append(BEGIN_AUTOCOMMIT)
        yield
        statements.append(END_AUTOCOMMIT)

    module.op = SimpleNamespace(
        execute=statements.append,
        get_context=lambda: SimpleNamespace(autocommit_block=_autocommit),
        get_bind=lambda: SimpleNamespace(
            execute=lambda *a, **k: SimpleNamespace(first=lambda: (1,) if invalid else None)))
    module.upgrade()
    return statements


def test_no_index_is_built_inside_the_upgrades_transaction():
    statements = _upgrade_statements()
    in_transaction = statements[:statements.index(BEGIN_AUTOCOMMIT)]
    in_autocommit = statements[statements.index(BEGIN_AUTOCOMMIT) + 1:statements.index(END_AUTOCOMMIT)]

    assert [s for s in in_transaction if re.search(r"\bINDEX\b", s)] == []
    for name, built in MEMBER_INDEXES.items():
        assert built in in_autocommit, name
    assert any("CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_messages_author_end_user" in s for s in in_autocommit)


def test_an_invalid_leftover_is_dropped_before_its_index_is_built_again():
    in_autocommit = _upgrade_statements(invalid=True)
    for name, built in MEMBER_INDEXES.items():
        dropped = in_autocommit.index(f"DROP INDEX CONCURRENTLY IF EXISTS {name};")
        assert dropped < in_autocommit.index(built), name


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
