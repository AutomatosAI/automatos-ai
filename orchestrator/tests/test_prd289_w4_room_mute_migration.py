"""prd289_w4_room_mute_20261203: ``chat_members.muted`` and the fifth push type (PRD-289 Wave 4, US-402).

* The revision chains onto ``messages_chat_created_index_20261203`` and sits under the one head: it is
  the head, or an ancestor of it (another revision may chain onto it later; then only the head pins
  move). Both head pins name it.
* The upgrade bounds its wait for a lock (``SET LOCAL lock_timeout``, set back to the default as its last
  statement), adds ``muted BOOLEAN NOT NULL DEFAULT false`` ``IF NOT EXISTS``, and widens
  ``ck_mobile_push_tickets_push_type`` to ``room_mention`` in one statement. It writes no row.
* The downgrade's statements sit inside ``downgrade``: it deletes the ``room_mention`` tickets, puts back
  the four-type CHECK and drops the column.
* The file names no table to create or drop, anywhere, prose included: ``scripts/generate_schema_baseline.py``
  reads every migration file as text for the tables it creates, and the upgrade part of it for the tables
  it drops.
* The models declare the same: ``ChatMember.muted`` (BOOLEAN, NOT NULL, default false) and the CHECK
  ``core.models.mobile_push.PUSH_TYPE_CHECK`` builds.
* On Postgres, inside a transaction rolled back at the end: over the schema ``create_all`` built (a
  database built that way and stamped), the upgrade twice changes nothing; from the schema at the
  previous head (the downgrade), the upgrade adds the column with every existing membership unmuted and
  widens the CHECK, and a second run changes nothing; the downgrade drops the ``room_mention`` tickets
  and keeps the others.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import text
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

import core.models  # noqa: F401  (registers every table on Base)
from core.models import mobile_push
from core.models.rooms import ChatMember

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION, PARENT = "prd289_w4_room_mute_20261203", "messages_chat_created_index_20261203"
MIGRATION = VERSIONS / f"{REVISION}.py"
TICKET_CHECK = "ck_mobile_push_tickets_push_type"
FIVE_TYPES = ("needs_answer", "review", "auto_message", "suggestion", "room_mention")
SET_LOCK_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
ADD_MUTED = "ALTER TABLE chat_members ADD COLUMN IF NOT EXISTS muted BOOLEAN NOT NULL DEFAULT false;"
DROP_MUTED = "ALTER TABLE chat_members DROP COLUMN IF EXISTS muted;"
DELETE_ROOM_TICKETS = "DELETE FROM mobile_push_tickets WHERE push_type = 'room_mention';"
# scripts/generate_schema_baseline.py's two patterns (``_created_by``, ``_final_state_dropped``).
BASELINE_CREATES = re.compile(r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?[\"']?([A-Za-z_]\w*)", re.I)
BASELINE_DROPS = re.compile(
    r"op\.drop_table\(\s*['\"]([A-Za-z_]\w*)['\"]|DROP TABLE\s+(?:IF EXISTS\s+)?[\"']?([A-Za-z_]\w*)", re.I)


def _assigned() -> dict:
    found = {}
    for node in ast.parse(MIGRATION.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                found[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return found


def _statements(step: str) -> list:
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    statements: list = []
    module.op = SimpleNamespace(execute=statements.append)
    getattr(module, step)()
    return statements


def _parents(down) -> list:
    return list(down) if isinstance(down, (list, tuple)) else [down] if down else []


def _revisions() -> dict:
    revisions = {}
    for path in VERSIONS.glob("*.py"):
        values = {}
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ("revision", "down_revision"):
                    values[node.targets[0].id] = ast.literal_eval(node.value)
        if isinstance(values.get("revision"), str):
            revisions[values["revision"]] = values.get("down_revision")
    return revisions


def _ancestors(revisions: dict, revision: str) -> set:
    seen, todo = set(), [revision]
    while todo:
        for parent in _parents(revisions.get(todo.pop())):
            if parent not in seen:
                seen.add(parent)
                todo.append(parent)
    return seen


def _check_in(statement: str) -> str:
    (found,) = re.findall(rf"ADD CONSTRAINT {TICKET_CHECK} CHECK \((.*)\);$", statement)
    return found


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_the_chat_index_and_sits_under_the_one_head():
    assert (_assigned()["revision"], _assigned()["down_revision"]) == (REVISION, PARENT)
    revisions = _revisions()
    assert [rev for rev, down in revisions.items() if PARENT in _parents(down)] == [REVISION]
    heads = set(revisions) - {parent for down in revisions.values() for parent in _parents(down)}
    assert len(heads) == 1
    (head,) = heads
    assert head == REVISION or REVISION in _ancestors(revisions, head)
    single_head = (ORCH / "tests" / "test_prd209_alembic_single_head.py").read_text(encoding="utf-8")
    assert REVISION in single_head and f'EXPECTED_HEAD = "{head}"' in single_head
    chain = (ORCH / "tests" / "test_prd236_w1_routes.py").read_text(encoding="utf-8")
    assert f'(versions / "{REVISION}.py")' in chain and f'down_revision = "{PARENT}"' in chain
    assert f"Revision ID: {REVISION}\nRevises: {PARENT}\n" in MIGRATION.read_text(encoding="utf-8")


def test_the_upgrade_bounds_its_wait_adds_the_column_and_widens_the_check():
    first, add_muted, widen, last = _statements("upgrade")

    assert (first, add_muted, last) == (SET_LOCK_TIMEOUT, ADD_MUTED, DEFAULT_LOCK_TIMEOUT)
    assert widen.startswith(f"ALTER TABLE mobile_push_tickets DROP CONSTRAINT IF EXISTS {TICKET_CHECK}, ")
    assert tuple(re.findall(r"'([a-z_]+)'", _check_in(widen))) == FIVE_TYPES
    for statement in _statements("upgrade"):
        assert not re.search(r"\b(UPDATE \w+ SET|DELETE FROM|INSERT INTO|DROP COLUMN)\b", statement), statement


def test_the_downgrade_deletes_room_mention_tickets_restores_four_types_and_drops_the_column():
    first, delete, restore, drop, last = _statements("downgrade")

    assert (first, delete, drop, last) == (SET_LOCK_TIMEOUT, DELETE_ROOM_TICKETS, DROP_MUTED, DEFAULT_LOCK_TIMEOUT)
    assert tuple(re.findall(r"'([a-z_]+)'", _check_in(restore))) == FIVE_TYPES[:4]


def test_the_schema_baseline_finds_no_table_created_or_dropped_in_the_file():
    """Both of ``generate_schema_baseline.py``'s patterns find nothing, over the whole file."""
    source = MIGRATION.read_text(encoding="utf-8")
    assert BASELINE_CREATES.findall(source) == []
    assert BASELINE_DROPS.findall(source) == []
    assert BASELINE_DROPS.findall(source.split("def downgrade")[0]) == []
    assert "op.create_table" not in source and "op.drop_table" not in source


def test_every_downgrade_statement_sits_inside_downgrade():
    source = MIGRATION.read_text(encoding="utf-8")
    above = source.split("def downgrade")[0]
    for statement in (DELETE_ROOM_TICKETS, DROP_MUTED):
        assert statement not in above and statement in source


def test_no_statement_has_a_bind_parameter_or_a_percent_sign():
    """``op.execute`` reads a string as ``text()``: ``:word`` would be a parameter."""
    for statement in _statements("upgrade") + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


def test_the_models_declare_what_the_upgrade_adds():
    column = ChatMember.__table__.c.muted
    assert column.nullable is False and column.server_default.arg.text == "false"
    assert column.default.arg is False
    members = str(CreateTable(ChatMember.__table__).compile(dialect=postgresql.dialect()))
    assert "muted BOOLEAN DEFAULT false NOT NULL" in members
    _first, _add, widen, _last = _statements("upgrade")
    assert mobile_push.PUSH_TYPES == FIVE_TYPES
    assert _check_in(widen) == mobile_push.PUSH_TYPE_CHECK


# --------------------------------------------------------------------------- Postgres (CI)


def _run(db, step: str) -> None:
    for statement in _statements(step):
        db.execute(text(statement))


def _muted_column(db):
    return db.execute(text(
        "SELECT data_type, is_nullable, column_default FROM information_schema.columns "
        "WHERE table_name = 'chat_members' AND column_name = 'muted'")).first()


def _ticket_check(db) -> str:
    return db.execute(text("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = :n"),
                      {"n": TICKET_CHECK}).scalar()


def _state(db) -> tuple:
    column = _muted_column(db)
    return (None if column is None else tuple(column)), _ticket_check(db)


def _seed(db, workspace_id: str) -> SimpleNamespace:
    """A person, a room of theirs with them as its member, a phone, and a ticket of each push type."""
    tag = uuid.uuid4().hex[:12]
    user = db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, true) RETURNING id"),
                      {"u": f"prd289w4-{tag}", "e": f"prd289w4-{tag}@t.test"}).scalar()
    room = db.execute(text(
        "INSERT INTO chats (id, user_id, workspace_id, title, visibility, kind, room_kind) VALUES "
        "(gen_random_uuid(), :u, CAST(:w AS uuid), 'Launch', 'private', 'room', 'channel') RETURNING id"),
        {"u": user, "w": workspace_id}).scalar()
    db.execute(text("INSERT INTO chat_members (id, chat_id, workspace_id, user_id, role) "
                    "VALUES (gen_random_uuid(), :c, CAST(:w AS uuid), :u, 'owner')"),
               {"c": room, "w": workspace_id, "u": user})
    device = str(uuid.uuid4())
    db.execute(text("INSERT INTO mobile_devices (id, workspace_id, user_id, kind, status) "
                    "VALUES (CAST(:id AS uuid), CAST(:ws AS uuid), :u, 'clerk', 'active')"),
               {"id": device, "ws": workspace_id, "u": user})
    tickets = {}
    for push_type in ("review", "room_mention"):
        tickets[push_type] = f"prd289w4-{uuid.uuid4().hex}"
        db.execute(text("INSERT INTO mobile_push_tickets (ticket_id, device_id, workspace_id, push_type) "
                        "VALUES (:t, CAST(:d AS uuid), CAST(:ws AS uuid), :p)"),
                   {"t": tickets[push_type], "d": device, "ws": workspace_id, "p": push_type})
    return SimpleNamespace(room=room, device=device, tickets=tickets)


def _memberships_muted(db, room) -> list:
    return db.execute(text("SELECT muted FROM chat_members WHERE chat_id = :c"), {"c": room}).scalars().all()


def test_over_create_all_the_column_and_check_are_there_and_the_upgrade_twice_changes_nothing(
        db_session, seed_workspace):
    seeded = _seed(db_session, seed_workspace())
    before = _state(db_session)
    assert before[0] == ("boolean", "NO", "false")
    assert all(f"'{push_type}'" in before[1] for push_type in FIVE_TYPES)

    _run(db_session, "upgrade")
    _run(db_session, "upgrade")

    assert _state(db_session) == before
    assert _memberships_muted(db_session, seeded.room) == [False]
    setting, default = db_session.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    assert setting == default


def test_from_the_previous_head_the_upgrade_adds_the_column_unmuted_and_a_second_run_changes_nothing(
        db_session, seed_workspace):
    seeded = _seed(db_session, seed_workspace())
    built = _state(db_session)

    _run(db_session, "downgrade")  # the schema at messages_chat_created_index_20261203
    column, check = _state(db_session)
    assert column is None and "'room_mention'" not in check and "'suggestion'" in check

    _run(db_session, "upgrade")
    assert _state(db_session) == built
    assert _memberships_muted(db_session, seeded.room) == [False]
    _run(db_session, "upgrade")
    assert _state(db_session) == built


def test_the_downgrade_drops_room_mention_tickets_and_keeps_the_others(db_session, seed_workspace):
    seeded = _seed(db_session, seed_workspace())

    _run(db_session, "downgrade")

    left = db_session.execute(text("SELECT ticket_id FROM mobile_push_tickets WHERE device_id = CAST(:d AS uuid)"),
                              {"d": seeded.device}).scalars().all()
    assert left == [seeded.tickets["review"]]
