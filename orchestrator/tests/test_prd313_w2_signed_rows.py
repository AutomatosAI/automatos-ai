"""PRD-313 US-204 — signed rows, on PostgreSQL: every way of writing a row signs it, the row read back checks,
a changed one does not, an old key still checks, and an erasure leaves a mark that somebody else cannot make."""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import psycopg2.extras
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from config import config
from core.database.database import engine
from core.workspaces import audit_signing
from core.workspaces.audit import AuditLog, AuditService, write_with_cursor
from core.workspaces.audit_canonical import ACTOR, CONTENT, FIXED, canonical, moment
from core.workspaces.audit_receipts import AuditReceipt, give_receipt, is_genuine
from core.workspaces.audit_signing import ALTERED, INTACT, KEY_UNKNOWN, NOT_SIGNED, check, known_keys
from services.audit_erasure import erase_person
from tests.helpers_audit_rows import remove_workspace_audit
from tests.helpers_prd313 import committed_world

FIRST, SECOND = "first-" + "k" * 32, "second-" + "k" * 32


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", FIRST)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", "")


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    """One connection from start to end, thrown away after it: some of these tests set its time zone, which stays when they commit, and
    from the pool the next test would get it."""
    with engine.connect() as connection:
        with Session(bind=connection) as session:
            yield session
        connection.invalidate()


def _read(db, row_id):
    db.rollback()
    return dict(db.execute(text("SELECT * FROM audit_logs WHERE id = :id"), {"id": row_id}).mappings().one())


def _checked(db, row_id):
    return check(_read(db, row_id), known_keys())


def _written(db, world, **fields):
    given = {"resource_type": "agent", "resource_id": 7, "resource_name": "Ada", "details": {"changed": ["name"]}, **fields}
    return AuditService(db).save(world.workspace, world.person, "agent:updated", **given).id


@pytest.fixture
def tamper(db):
    """What somebody with the database's own password can do: the guard is off for the length of a change."""
    def change(row_id, **columns):
        said = ", ".join(f"{name} = :{name}" for name in columns)
        with engine.begin() as conn:
            conn.execute(text("SET LOCAL session_replication_role = 'replica'"))
            conn.execute(text(f"UPDATE audit_logs SET {said} WHERE id = :id"), {**columns, "id": row_id})
    return change


@pytest.mark.parametrize("details", [
    {}, {"n": 1, "f": 0.1, "whole": 1.0, "big": 1e22, "small": 1e-7, "zero": -0.0, "long": 2 ** 200, "third": 1 / 3},
    {"é": "Éloïse 🎉  ", "quote": 'a "b" \\ c', "nul": "a\x00b", "half": "\ud83d"},
    {"b": [1, {"z": None, "a": True}], "a": {"when": datetime(2026, 3, 1, 9, 0, tzinfo=timezone(timedelta(hours=5)))}},
    {"id": uuid.UUID(int=7), "cost": Decimal("1.10"), 5: "a number as a key", "nan": float("nan")},
    {"long": "x" * 70_000},
])
def test_a_row_read_back_gives_the_same_digest(db, world, details):
    assert _checked(db, _written(db, world, details=details, resource_name="Ñandú " * 60)) == INTACT


@pytest.mark.parametrize("zone", ["UTC", "Asia/Tokyo", "America/St_Johns"])
def test_the_databases_time_zone_does_not_matter(db, world, zone):
    db.execute(text(f"SET TIME ZONE '{zone}'"))
    row_id = _written(db, world)
    db.execute(text("SET TIME ZONE 'UTC'"))
    db.commit()
    assert _checked(db, row_id) == INTACT


def test_the_time_is_the_one_the_database_would_have_given(db, world):
    db.execute(text("SET LOCAL TIME ZONE 'Asia/Tokyo'"))
    started = db.execute(text("SELECT now() AT TIME ZONE 'UTC'")).scalar_one()
    row = AuditService(db).add(world.workspace, None, "agent:updated")
    db.commit()
    assert _read(db, row.id)["created_at"] == started


def test_every_way_of_writing_a_row_signs_it(db, world):
    service = AuditService(db)
    ids = [service.save(world.workspace, world.person, "agent:updated").id,
           service.log(world.workspace, None, "agent:updated", actor_type="system").id]
    added = service.add(world.workspace, None, "agent:updated")
    bare = AuditLog(workspace_id=world.workspace, action="agent:updated")
    aware = AuditLog(workspace_id=world.workspace, action="agent:updated",
                     created_at=datetime(2026, 1, 2, tzinfo=timezone.utc).replace(tzinfo=None))
    nowhere = AuditLog(workspace_id=None, action="gdpr:erasure")
    db.add_all([bare, aware, nowhere])
    db.commit()
    raw = engine.raw_connection()
    try:
        with raw.cursor(cursor_factory=psycopg2.extras.DictCursor) as cursor:
            write_with_cursor(cursor, AuditLog(workspace_id=world.workspace, action="document:created", details={"n": 1.0}))
        raw.commit()
    finally:
        raw.close()
    ids += [added.id, bare.id, aware.id, nowhere.id, world.rows("document:created")[0].id]
    assert [_checked(db, each) for each in ids] == [INTACT] * 7


@pytest.mark.parametrize("change", [
    {"action": "agent:deleted"}, {"actor_type": "agent"}, {"resource_type": "tool"}, {"created_at": datetime(2020, 1, 1)},
    {"workspace_id": str(uuid.UUID(int=9))}, {"event_id": str(uuid.UUID(int=9))},
    {"user_id": 1}, {"user_id": None}, {"ip_address": "203.0.113.1"}, {"user_agent": "another"},
    {"resource_id": "8"}, {"resource_name": "Bob"}, {"details": '{"changed": []}'},
    {"signature": "0" * 64}, {"actor_digest": "0" * 64}, {"actor_salt": "0" * 64}, {"content_salt": None}, {"event_id": None},
    {"actor_erased": True}, {"user_id": None, "actor_salt": None, "actor_erased": True},
    {"user_id": 0, "actor_salt": None, "actor_erased": True},
    {"resource_id": None, "resource_name": None, "details": "{}", "content_salt": None, "content_erased": True},
])
def test_a_changed_row_is_caught(db, world, tamper, change):
    row_id = _written(db, world)
    tamper(row_id, **change)
    assert _checked(db, row_id) == ALTERED


def test_a_part_and_its_digest_changed_together_are_caught(db, world, tamper):
    """No key is needed to make a digest, so the signature has to catch it."""
    row_id = _written(db, world)
    row = {**_read(db, row_id), "resource_name": "Bob"}
    tamper(row_id, resource_name="Bob", content_digest=audit_signing.part_digest(row, audit_signing.CONTENT, row["content_salt"]))
    assert _checked(db, row_id) == ALTERED


def test_a_row_with_its_signature_taken_away_is_not_signed(db, world, tamper):
    row_id = _written(db, world)
    tamper(row_id, signature=None, key_id=None)
    assert _checked(db, row_id) == NOT_SIGNED


def test_a_copy_of_a_signed_row_is_refused(db, world):
    row = _read(db, _written(db, world))
    names = ", ".join(name for name in row if name != "id")
    with pytest.raises(IntegrityError):
        db.execute(text(f"INSERT INTO audit_logs ({names}) SELECT {names} FROM audit_logs WHERE id = :id"), {"id": row["id"]})
    db.rollback()


def test_a_row_signed_by_an_old_key_still_checks(db, world, monkeypatch):
    old = _written(db, world)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", SECOND)
    assert _checked(db, old) == KEY_UNKNOWN
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", f" {FIRST} ,")
    new = _written(db, world)
    assert (_checked(db, old), _checked(db, new)) == (INTACT, INTACT)
    assert _read(db, old)["key_id"] != _read(db, new)["key_id"]


@pytest.mark.parametrize("none", ["", "too-short"])
def test_without_a_key_a_row_has_its_digests_and_no_signature(db, world, monkeypatch, tamper, none):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", none)
    row_id = _written(db, world)
    assert _checked(db, row_id) == NOT_SIGNED and _read(db, row_id)["content_digest"]
    tamper(row_id, resource_name="Bob")
    assert _checked(db, row_id) == ALTERED


def test_a_row_from_before_is_not_signed(db, world):
    row_id = db.execute(text("INSERT INTO audit_logs (workspace_id, action) VALUES (:ws, 'agent:created') RETURNING id"),
                        {"ws": world.workspace}).scalar_one()
    db.commit()
    assert _checked(db, row_id) == NOT_SIGNED
    assert audit_signing.mark(_read(db, row_id), audit_signing.CONTENT_PART) is None  # there is no digest to tie it to


def test_an_erasure_leaves_a_mark_that_checks(db, world, tamper):
    row_id = _written(db, world, details={"email": world.email})
    erase_person(db, world.person)
    db.commit()
    row = _read(db, row_id)
    assert (row["actor_salt"], row["content_salt"], row["user_id"], row["details"]) == (None, None, None, {})
    assert check(row, known_keys()) == INTACT
    other = _written(db, world)
    tamper(row_id, details='{"changed": ["name"]}')
    assert _checked(db, row_id) == ALTERED
    tamper(other, user_id=None, ip_address=None, user_agent=None, actor_salt=None, actor_erased=True, actor_mark=row["actor_mark"])
    assert _checked(db, other) == ALTERED  # a mark is for one part of one row


def test_an_erasure_by_a_later_key_checks_too(db, world, monkeypatch):
    row_id = _written(db, world)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", SECOND)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", FIRST)
    erase_person(db, world.person)
    db.commit()
    assert _checked(db, row_id) == INTACT


def test_an_unsigned_row_can_be_erased(db, world, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    row_id = _written(db, world)
    erase_person(db, world.person)
    db.commit()
    assert _checked(db, row_id) == NOT_SIGNED and _read(db, row_id)["actor_erased"] is True


def test_signed_rows_are_not_erased_without_a_key(db, world, monkeypatch):
    """They would read as altered for good. Any key will do, once one is set."""
    row_id = _written(db, world)
    for none in ("", "too-short"):
        monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", none)
        with pytest.raises(audit_signing.NoKey, match="AUDIT_SIGNING_KEY"):
            erase_person(db, world.person)
        db.rollback()
    assert _read(db, row_id)["user_id"] == world.person
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", SECOND)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", FIRST)
    erase_person(db, world.person)
    db.commit()
    assert _checked(db, row_id) == INTACT and _read(db, row_id)["user_id"] is None


def test_a_key_of_any_bytes_signs(db, world, monkeypatch):
    """What Python makes of an environment variable that is not UTF-8."""
    odd = b"\xff\xfe".decode("utf-8", "surrogateescape") * 20
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", odd)
    assert _checked(db, _written(db, world)) == INTACT


def test_what_is_wrong_with_the_key_is_said_once(monkeypatch, caplog):
    short = uuid.uuid4().hex[:20]
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", short)
    assert [audit_signing.signing_key() for _ in range(3)] == [None] * 3
    assert len(caplog.records) == 1 and short not in caplog.text


def test_a_signature_that_is_no_signature_is_only_wrong(db, world, tamper):
    row_id = _written(db, world)
    erase_person(db, world.person)
    db.commit()
    name = _read(db, row_id)["key_id"]
    for change in ({"actor_mark": f"{name}:é"}, {"signature": "é"}):
        tamper(row_id, **change)
        assert _checked(db, row_id) == ALTERED


def test_a_mark_by_a_key_that_is_gone_cannot_be_checked(db, world, monkeypatch):
    """The row's own key is still here. It is not called altered."""
    row_id = _written(db, world)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", SECOND)
    erase_person(db, world.person)
    db.commit()
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", FIRST)
    assert _checked(db, row_id) == KEY_UNKNOWN


@pytest.mark.parametrize("zone", ["UTC", "Asia/Tokyo"])
def test_a_time_or_an_id_given_another_way_checks(db, world, zone):
    db.execute(text(f"SET TIME ZONE '{zone}'"))
    when = datetime(2026, 3, 1, 9, 0, tzinfo=timezone(timedelta(hours=5)))
    row = AuditLog(workspace_id=world.workspace, user_id=str(world.person), action="agent:updated", created_at=when)
    db.add(row)
    db.commit()
    read = _read(db, row.id)
    assert check(read, known_keys()) == INTACT and read["created_at"] == datetime(2026, 3, 1, 4, 0)


def test_a_row_with_no_workspace_can_be_written_with_a_cursor(db):
    with engine.connect() as conn:
        with conn.connection.cursor() as cursor:
            write_with_cursor(cursor, AuditLog(action="gdpr:erasure", actor_type="system"))
            cursor.execute("SELECT workspace_id, signature FROM audit_logs ORDER BY id DESC LIMIT 1")
            workspace, signed = cursor.fetchone()
        conn.connection.rollback()
    assert workspace is None and signed


def test_every_column_is_signed_or_says_why_not():
    """A column that is added later must be put in one of the groups, or here."""
    not_signed = {"id",  # not known yet when the row is signed: its seal ties it to the row
                  "actor_salt", "content_salt", "actor_digest", "content_digest", "actor_erased", "content_erased",
                  "actor_mark", "content_mark", "key_id", "signature"}  # what the check itself is made with
    signed = {*FIXED, *ACTOR, *CONTENT}
    assert signed | not_signed == {column.name for column in AuditLog.__table__.columns} and not signed & not_signed


def test_nothing_writes_a_row_without_signing_it():
    """A bulk insert or plain SQL would pass by the listener that signs."""
    orchestrator = Path(__file__).resolve().parents[1]
    past_it = re.compile(r"insert\(\s*AuditLog\b|INSERT INTO audit_logs\b|bulk_\w+\(\s*AuditLog\b", re.IGNORECASE)
    skipped = {"tests", "alembic", "venv", "node_modules", "__pycache__"}
    found = [str(path.relative_to(orchestrator)) for path in orchestrator.rglob("*.py")
             if not skipped & set(path.relative_to(orchestrator).parts) and past_it.search(path.read_text(encoding="utf-8"))]
    assert found == ["core/workspaces/audit.py"]  # the writer's own, for a cursor


def test_a_receipt_is_signed(db, world):
    receipt = give_receipt(db, "rows_expired", world.workspace, rows=3, ids=[[1, 3]])
    db.commit()
    db.expire_all()
    read = db.get(AuditReceipt, receipt.id)
    assert is_genuine(read, known_keys())
    read.body = {**read.body, "rows": 4}
    assert not is_genuine(read, known_keys())
    db.rollback()
    remove_workspace_audit(db, world.workspace)
    db.commit()


def test_the_key_is_never_in_the_row(db, world):
    row = _read(db, _written(db, world))
    assert FIRST not in str(row) and len(row["key_id"]) == 16


@pytest.mark.parametrize("one, other", [(1, 1.0), (100, 1e2), (0, -0.0), (10 ** 22, 1e22), ([1, 2], (1, 2)), ({"a": 1, "b": 2}, {"b": 2, "a": 1})])
def test_the_same_value_is_written_the_same_way(one, other):
    assert canonical(one) == canonical(other)


@pytest.mark.parametrize("one, other", [(1, "1"), (None, "null"), (True, 1), ({"a": None}, {}), ([1, 2], [12]), ("a", "A"), ([], {})])
def test_different_values_are_not(one, other):
    assert canonical(one) != canonical(other)


def test_a_time_with_a_zone_is_written_in_utc():
    assert moment(datetime(2026, 1, 1, 1, tzinfo=timezone(timedelta(hours=1)))) == "2026-01-01T00:00:00.000000"
