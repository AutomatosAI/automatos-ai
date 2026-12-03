"""prd289_w4_room_mute_20261203: ``chat_members.muted`` and the fifth push type (PRD-289 Wave 4, US-402).

* The revision chains onto ``prd288_w3_records_and_pages_20261203`` (PRD-288 Wave 3's) and sits under the one head: it is
  the head, or an ancestor of it (another revision may chain onto it later; then only the head pins
  move). Both head pins name it.
* The upgrade has two parts, as ``prd289_w1_rooms_20261202``'s. In the transaction, between a bounded wait
  for a lock (``SET LOCAL lock_timeout``) and its reset, only steps that read no table: ``muted BOOLEAN NOT
  NULL DEFAULT false`` ``IF NOT EXISTS``, and ``ck_mobile_push_tickets_push_type`` swapped for the wider
  rule ``NOT VALID`` in one statement, run only while the database's rule does not allow ``room_mention``
  (``pg_get_constraintdef``). Then, in an ``autocommit_block``, the rule validated in its own statement.
  It writes no row. The downgrade stays in its transaction.
* The downgrade's statements sit inside ``downgrade``: it deletes the ``room_mention`` tickets, puts back
  the four-type CHECK and drops the column.
* The file names no table to create or drop, anywhere, prose included: ``scripts/generate_schema_baseline.py``
  reads every migration file as text for the tables it creates, and the upgrade part of it for the tables
  it drops.
* The models declare the same: ``ChatMember.muted`` (BOOLEAN, NOT NULL, default false) and the CHECK
  ``core.models.mobile_push.PUSH_TYPE_CHECK`` builds.
* On Postgres, inside a transaction rolled back at the end (so the ``autocommit_block`` is the test's
  transaction): over the schema ``create_all`` built (a database built that way and stamped), where the
  rule already allows ``room_mention``, the upgrade twice changes nothing and the swap never runs (the
  same validated rule, by its oid); from the schema at the previous head (the downgrade), the
  transaction's part adds the column with every existing membership unmuted and the wider rule not yet
  validated, the validate step validates it over the existing tickets, and a second run changes
  nothing; the downgrade drops the ``room_mention`` tickets and keeps the others.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import uuid
from contextlib import contextmanager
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
REVISION, PARENT = "prd289_w4_room_mute_20261203", "prd288_w3_records_and_pages_20261203"
MIGRATION = VERSIONS / f"{REVISION}.py"
TICKET_CHECK = "ck_mobile_push_tickets_push_type"
FIVE_TYPES = ("needs_answer", "review", "auto_message", "suggestion", "room_mention")
SET_LOCK_TIMEOUT = "SET LOCAL lock_timeout = '10s';"
DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
ADD_MUTED = "ALTER TABLE chat_members ADD COLUMN IF NOT EXISTS muted BOOLEAN NOT NULL DEFAULT false;"
DROP_MUTED = "ALTER TABLE chat_members DROP COLUMN IF EXISTS muted;"
DELETE_ROOM_TICKETS = "DELETE FROM mobile_push_tickets WHERE push_type = 'room_mention';"
VALIDATE = f"ALTER TABLE mobile_push_tickets VALIDATE CONSTRAINT {TICKET_CHECK};"
SWAP = (f"ALTER TABLE mobile_push_tickets DROP CONSTRAINT IF EXISTS {TICKET_CHECK}, "
        f"ADD CONSTRAINT {TICKET_CHECK} CHECK (")
ALLOWS_ROOM_MENTION = "strpos(pg_get_constraintdef(oid), '''room_mention''') > 0"
BEGIN_AUTOCOMMIT, END_AUTOCOMMIT = "<autocommit begins>", "<autocommit ends>"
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


def _module():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _statements(step: str) -> list:
    """What ``step`` sends, with markers around its ``autocommit_block``."""
    module = _module()
    statements: list = []

    @contextmanager
    def _autocommit():
        statements.append(BEGIN_AUTOCOMMIT)
        yield
        statements.append(END_AUTOCOMMIT)

    module.op = SimpleNamespace(execute=statements.append,
                                get_context=lambda: SimpleNamespace(autocommit_block=_autocommit))
    getattr(module, step)()
    return statements


def _sql(statements: list) -> list:
    return [s for s in statements if s not in (BEGIN_AUTOCOMMIT, END_AUTOCOMMIT)]


def _in_transaction(statements: list) -> list:
    return statements[:statements.index(BEGIN_AUTOCOMMIT)]


def _in_autocommit(statements: list) -> list:
    return statements[statements.index(BEGIN_AUTOCOMMIT) + 1:statements.index(END_AUTOCOMMIT)]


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
    """The rule the statement adds: the downgrade's validated, the upgrade's ``NOT VALID`` in its block."""
    (found,) = re.findall(rf"ADD CONSTRAINT {TICKET_CHECK} CHECK \((.*?)\)(?: NOT VALID)?;", statement)
    return found


# --------------------------------------------------------------------------- the file


def test_the_revision_chains_onto_its_parent_and_sits_under_the_one_head():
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


def test_the_upgrade_bounds_its_wait_adds_the_column_and_widens_the_check_only_when_narrower():
    statements = _statements("upgrade")
    first, add_muted, widen, last = _in_transaction(statements)

    assert (first, add_muted, last) == (SET_LOCK_TIMEOUT, ADD_MUTED, DEFAULT_LOCK_TIMEOUT)
    assert widen.startswith("DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_constraint ")
    assert "conrelid = to_regclass('mobile_push_tickets')" in widen and f"conname = '{TICKET_CHECK}'" in widen
    assert ALLOWS_ROOM_MENTION in widen
    assert SWAP in widen and widen.endswith(") NOT VALID; END IF; END $$;")
    assert tuple(re.findall(r"'([a-z_]+)'", _check_in(widen))) == FIVE_TYPES
    assert statements[-1] == END_AUTOCOMMIT
    for statement in _sql(statements):
        assert not re.search(r"\b(UPDATE \w+ SET|DELETE FROM|INSERT INTO|DROP COLUMN)\b", statement), statement


def test_the_transaction_reads_no_ticket_and_the_validate_runs_outside_it():
    """Validating the rule reads every ticket: never while the transaction holds ACCESS EXCLUSIVE on them."""
    statements = _statements("upgrade")

    assert not [s for s in _in_transaction(statements) if "VALIDATE CONSTRAINT" in s]
    assert _in_autocommit(statements) == [VALIDATE]
    assert _module().LOCK_TIMEOUT == "10s"


def test_the_downgrade_stays_in_its_transaction():
    assert BEGIN_AUTOCOMMIT not in _statements("downgrade")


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
    for statement in _sql(_statements("upgrade")) + _statements("downgrade"):
        assert not re.search(r"(?<![:\w]):\w", statement) and "%" not in statement


def test_the_models_declare_what_the_upgrade_adds():
    column = ChatMember.__table__.c.muted
    assert column.nullable is False and column.server_default.arg.text == "false"
    assert column.default.arg is False
    members = str(CreateTable(ChatMember.__table__).compile(dialect=postgresql.dialect()))
    assert "muted BOOLEAN DEFAULT false NOT NULL" in members
    _first, _add, widen, _last = _in_transaction(_statements("upgrade"))
    assert mobile_push.PUSH_TYPES == FIVE_TYPES
    assert _check_in(widen) == mobile_push.PUSH_TYPE_CHECK


# --------------------------------------------------------------------------- Postgres (CI)


def _run(db, step: str, *, validate: bool = True) -> None:
    """``step`` on the test's transaction: its ``autocommit_block`` stays inside it. ``validate`` False
    stops the upgrade where its transaction would commit, before the validate step."""
    statements = _statements(step)
    if not validate:
        statements = _in_transaction(statements)
    for statement in _sql(statements):
        db.execute(text(statement))


def _rule(db) -> tuple:
    """The rule's oid (a new one when it is added again) and whether it is validated."""
    return tuple(db.execute(text(
        "SELECT oid, convalidated FROM pg_constraint WHERE conrelid = to_regclass('mobile_push_tickets') "
        "AND conname = :n"), {"n": TICKET_CHECK}).one())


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
    before, rule = _state(db_session), _rule(db_session)
    assert before[0] == ("boolean", "NO", "false")
    assert all(f"'{push_type}'" in before[1] for push_type in FIVE_TYPES)
    assert rule[1] is True

    _run(db_session, "upgrade")
    _run(db_session, "upgrade")

    assert _state(db_session) == before
    assert _rule(db_session) == rule  # the swap never ran: the same validated rule
    assert _memberships_muted(db_session, seeded.room) == [False]
    setting, default = db_session.execute(text(
        "SELECT setting, reset_val FROM pg_settings WHERE name = 'lock_timeout'")).one()
    assert setting == default


def test_from_the_previous_head_the_upgrade_adds_the_column_unmuted_and_a_second_run_changes_nothing(
        db_session, seed_workspace):
    seeded = _seed(db_session, seed_workspace())
    built = _state(db_session)

    _run(db_session, "downgrade")  # the schema at prd288_w3_records_and_pages_20261203
    column, check = _state(db_session)
    assert column is None and "'room_mention'" not in check and "'suggestion'" in check
    narrow = _rule(db_session)

    _run(db_session, "upgrade", validate=False)  # the transaction's part: swapped, not yet validated
    swapped = _rule(db_session)
    assert swapped[0] != narrow[0] and swapped[1] is False
    assert "'room_mention'" in _ticket_check(db_session)
    assert _memberships_muted(db_session, seeded.room) == [False]

    _run(db_session, "upgrade")  # the whole upgrade: the swap is skipped, the validate step validates
    assert _rule(db_session) == (swapped[0], True)
    assert _state(db_session) == built
    _run(db_session, "upgrade")
    assert _state(db_session) == built and _rule(db_session) == (swapped[0], True)


def test_the_downgrade_drops_room_mention_tickets_and_keeps_the_others(db_session, seed_workspace):
    seeded = _seed(db_session, seed_workspace())

    _run(db_session, "downgrade")

    left = db_session.execute(text("SELECT ticket_id FROM mobile_push_tickets WHERE device_id = CAST(:d AS uuid)"),
                              {"d": seeded.device}).scalars().all()
    assert left == [seeded.tickets["review"]]
