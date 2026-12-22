"""PRD-313 US-206 and US-207 — the check, on PostgreSQL. Each thing somebody with the database's own password can do
to the log is done here and is caught (the table in §4.6), and what an erasure and retention do is not reported."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import engine
from core.workspaces.audit import AuditLog, AuditService
from core.workspaces.audit_canonical import CONTENT, part_digest, row_hash, rows_hash, seal_hash
from core.workspaces.audit_seals import AuditSeal, in_chain
from core.workspaces.audit_signing import NoKey
from scripts import check_audit_log
from services import audit_check, audit_sealing
from services.audit_anchor import NotAnAnchor, make_anchor
from services.audit_check import CheckRunning, check_chain, snapshot
from services.audit_erasure import close_workspace, erase_person, tidy
from services.audit_retention import sweep_expired_audit_logs
from services.audit_sealing import seal_new_rows
from tests.helpers_audit_rows import forget_every_seal, remove_audit_rows
from tests.helpers_prd313 import as_person, committed_world, rows, signed_in_api

KEY, ANOTHER = "check-" + "k" * 32, "another-" + "k" * 32


@pytest.fixture(autouse=True)
def key(monkeypatch):
    forget_every_seal()
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", KEY)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", "")
    yield
    forget_every_seal()


@pytest.fixture
def signing_is_not_new(monkeypatch):
    """The install has signed for longer than a day."""
    monkeypatch.setattr("services.audit_check.signing_is_new", lambda *_: False)
    monkeypatch.setattr(audit_sealing, "signing_is_new", lambda *_: False)


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session


@pytest.fixture
def sealed(db, world, signing_is_not_new):
    """Three seals of two rows each. The numbers of the rows."""
    ids = []
    for _ in range(3):
        ids += [AuditService(db).save(world.workspace, world.person, "agent:updated", resource_name="Ada",
                                      details={"email": world.email}).id for _ in range(2)]
        seal_new_rows(db)
    return ids


def _force(statement, **values):
    """With the guard off."""
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL session_replication_role = 'replica'"))
        return conn.execute(text(statement), values)


def _check(world, anchor=None):
    with snapshot() as db:
        return check_chain(db, world.workspace, anchor).as_dict()


def _found(world, anchor=None):
    report = _check(world, anchor)
    assert report["intact"] is not bool(report["problems"])
    return report["problem_counts"]


def _row(db, row_id):
    db.rollback()
    return dict(db.execute(text("SELECT * FROM audit_logs WHERE id = :id"), {"id": row_id}).mappings().one())


def test_an_untouched_log_is_intact(db, world, sealed):
    AuditService(db).save(world.workspace, world.person, "agent:updated")
    report = _check(world)
    assert report["intact"] and report["signing"] and report["problems"] == []
    assert report["rows"] == {"checked": 7, "erased": 0, "expired": 0, "not_signed": 0, "not_sealed_yet": 1}
    assert report["seals"] == {"checked": 3, "not_signed": 0} and report["last_seal"]["number"] == 3
    assert report["oldest_unsealed"]


@pytest.mark.parametrize("change", [
    "action = 'agent:deleted'", "user_id = NULL", "details = '{}'", "resource_name = 'Eve'", "created_at = now()",
    "workspace_id = gen_random_uuid()", "signature = NULL", "signature = NULL, key_id = NULL", "event_id = NULL",
    "actor_type = 'agent'", "key_id = 'another'",
])
def test_an_edited_row_is_found(world, sealed, change):
    _force(f"UPDATE audit_logs SET {change} WHERE id = :id", id=sealed[2])
    kind = "key_unknown" if change.startswith("key_id") else "altered"
    if kind == "key_unknown":  # the seal says what the row was, and its own key is known
        assert _found(world) == {}
    else:
        assert _found(world) == {"altered": 1} and _check(world)["problems"][0] == {"kind": "altered", "row": sealed[2], "seal": 2}


def test_a_row_edited_with_its_digest_and_unsigned_is_found(db, world, sealed):
    """Everything that can be done without the key: the digest made anew, and the signature gone."""
    row = {**_row(db, sealed[0]), "resource_name": "Eve"}
    _force("UPDATE audit_logs SET resource_name = 'Eve', content_digest = :digest, signature = NULL, key_id = NULL WHERE id = :id",
           id=sealed[0], digest=part_digest(row, CONTENT, row["content_salt"]))
    assert _found(world) == {"altered": 1}


def test_an_edit_to_an_erased_row_is_found(db, world, sealed):
    erase_person(db, world.person)
    db.commit()
    assert _check(world)["rows"]["erased"] == 6 and _found(world) == {}
    _force("UPDATE audit_logs SET user_id = 1 WHERE id = :id", id=sealed[0])
    _force("UPDATE audit_logs SET action = 'agent:deleted' WHERE id = :id", id=sealed[1])
    assert _found(world) == {"altered": 2}


def test_a_part_emptied_without_a_signed_mark_is_found(world, sealed):
    emptied = "user_id = NULL, ip_address = NULL, user_agent = NULL, actor_salt = NULL, actor_erased = true"
    _force(f"UPDATE audit_logs SET {emptied} WHERE id = :id", id=sealed[0])
    _force(f"UPDATE audit_logs SET {emptied}, signature = NULL, key_id = NULL WHERE id = :id", id=sealed[1])
    assert _found(world) == {"altered": 2}


def test_an_older_row_emptied_without_a_mark_is_found(db, world):
    """It never had a signature. One that was erased before its first seal got its mark then."""
    old = [db.execute(text("INSERT INTO audit_logs (workspace_id, user_id, action) VALUES (:ws, :p, 'agent:created') "
                           "RETURNING id"), {"ws": world.workspace, "p": person}).scalar_one() for person in (world.person, None)]
    erase_person(db, world.person)
    db.commit()
    seal_new_rows(db)
    assert _found(world) == {} and _check(world)["rows"]["not_signed"] == 2
    _force("UPDATE audit_logs SET details = '{}', content_salt = NULL, content_erased = true WHERE id = :id", id=old[1])
    assert _found(world) == {"altered": 1}


def test_a_row_added_later_is_found(db, world, sealed):
    """Before it is sealed, and after."""
    _force("INSERT INTO audit_logs (workspace_id, action) VALUES (:ws, 'agent:created')", ws=world.workspace)
    assert _found(world) == {"not_signed": 1}
    seal_new_rows(db)
    assert _found(world) == {"not_signed": 1}


def test_a_row_taken_away_is_found(world, sealed):
    _force("DELETE FROM audit_logs WHERE id = :id", id=sealed[3])
    assert _check(world)["problems"] == [{"kind": "missing", "row": sealed[3], "seal": 2}]


def test_a_row_taken_away_with_its_place_in_the_seal_is_found(world, sealed):
    _force("DELETE FROM audit_logs WHERE id = :id", id=sealed[3])
    _force("DELETE FROM audit_seal_rows WHERE row_id = :id", id=sealed[3])
    assert _found(world) == {"seal_altered": 1}


def test_a_seal_made_again_without_the_key_is_found(db, world, sealed):
    """The row goes, and the seal's list, count and hash are made to agree."""
    _force("DELETE FROM audit_logs WHERE id = :id", id=sealed[1])
    _force("DELETE FROM audit_seal_rows WHERE row_id = :id", id=sealed[1])
    seal = db.query(AuditSeal).filter_by(workspace_id=world.workspace, number=1).one()
    said = {column.name: getattr(seal, column.name) for column in AuditSeal.__table__.columns}
    said.update(rows=1, last_row_id=sealed[0], rows_hash=rows_hash([(sealed[0], row_hash(_row(db, sealed[0])), True)]))
    _force("UPDATE audit_seals SET rows = 1, last_row_id = :last, rows_hash = :rows, hash = :hash WHERE id = :id",
           id=said["id"], last=sealed[0], rows=said["rows_hash"], hash=seal_hash(said))
    assert _found(world) == {"seal_altered": 2}  # its signature, and the next one does not follow it
    _force("UPDATE audit_seals SET signature = NULL, key_id = NULL WHERE id = :id", id=said["id"])
    _force("UPDATE audit_seals SET created_at = created_at - interval '3 days' WHERE id = :id",
           id=db.query(AuditSeal.id).filter_by(workspace_id=world.workspace, number=2).scalar())
    assert "seal_altered" in _found(world)


@pytest.mark.parametrize("number, found", [(1, {"seal_missing": 1}), (2, {"seal_missing": 1})])
def test_a_seal_taken_away_with_its_rows_is_found(world, sealed, number, found):
    _force("DELETE FROM audit_logs WHERE id = ANY(:ids)", ids=sealed[number * 2 - 2:number * 2])
    _force("DELETE FROM audit_seal_rows WHERE row_id = ANY(:ids)", ids=sealed[number * 2 - 2:number * 2])
    _force("DELETE FROM audit_seals WHERE workspace_id = :ws AND number = :n", ws=world.workspace, n=number)
    assert _found(world) == found


def test_what_retention_removes_is_counted_and_not_reported(db, world, signing_is_not_new):
    old = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=900)
    recent = AuditService(db).save(world.workspace, world.person, "agent:updated")
    db.add(AuditLog(workspace_id=world.workspace, action="agent:updated", created_at=old))
    db.commit()
    seal_new_rows(db)
    sweep_expired_audit_logs(db)
    report = _check(world)
    assert report["intact"] and report["rows"]["expired"] == 1 and recent
    _force("UPDATE audit_receipts SET body = jsonb_set(body, '{ids}', '[[1, 2000000000]]') WHERE workspace_id = :ws", ws=world.workspace)
    assert _found(world) == {"missing": 1}  # a receipt somebody changed accounts for nothing


def test_seals_that_expired_are_not_missed(db, world, signing_is_not_new):
    for days in (900, 800, 1):
        then = datetime.now(timezone.utc) - timedelta(days=days)
        db.add(AuditLog(workspace_id=world.workspace, action="agent:updated", created_at=then.replace(tzinfo=None)))
        db.commit()
        seal_new_rows(db, every_row=True, now=then)
    early = make_anchor(db, world.workspace)
    sweep_expired_audit_logs(db)
    seal_new_rows(db)
    report = _check(world, early)
    assert report["intact"], report["problems"]
    assert report["last_seal"]["number"] > 3 or report["seals"]["checked"] == 1
    _force("UPDATE audit_receipts SET signature = 'no' WHERE workspace_id = :ws AND kind = 'seals_expired'", ws=world.workspace)
    assert _found(world) == {"seal_missing": 1}


def test_a_whole_chain_taken_away_leaves_its_receipt(db, world, signing_is_not_new):
    for days in (900, 1):
        then = datetime.now(timezone.utc) - timedelta(days=days)
        db.add(AuditLog(workspace_id=world.workspace, action="agent:updated", created_at=then.replace(tzinfo=None)))
        db.commit()
        seal_new_rows(db, every_row=True, now=then)
    sweep_expired_audit_logs(db)
    _wipe(world)
    assert _found(world) == {"seal_missing": 1}


def _wipe(world, above=0):
    """The newest seals, with their rows."""
    where = "workspace_id = :ws AND number > :above"
    _force(f"DELETE FROM audit_logs WHERE id IN (SELECT row_id FROM audit_seal_rows r JOIN audit_seals s ON s.id = r.seal_id "
           f"WHERE s.{where}) OR (workspace_id = :ws AND id NOT IN (SELECT row_id FROM audit_seal_rows))", ws=world.workspace, above=above)
    _force(f"DELETE FROM audit_seal_rows WHERE seal_id IN (SELECT id FROM audit_seals WHERE {where})", ws=world.workspace, above=above)
    _force(f"DELETE FROM audit_seals WHERE {where}", ws=world.workspace, above=above)


@pytest.mark.parametrize("above", [2, 1, 0])
def test_only_an_anchor_shows_that_the_newest_seals_were_cut_off(db, world, sealed, above):
    """An old copy of the database put back looks the same; ``above=0`` is the whole chain gone."""
    anchor = json.loads(json.dumps(make_anchor(db, world.workspace)))
    db.rollback()
    assert _check(world, anchor)["anchor"] == {"signature": "intact", "made_at": anchor["made_at"], "number": 3, "seal": "here"}
    _wipe(world, above)
    assert _found(world) == {}
    assert _found(world, anchor) == {"anchored_seal_gone": 1}


def test_a_chain_grown_again_to_the_same_length_is_found(db, world, sealed):
    anchor = make_anchor(db, world.workspace)
    db.rollback()
    _wipe(world, 2)
    AuditService(db).save(world.workspace, world.person, "agent:updated")
    seal_new_rows(db)
    assert _check(world, anchor)["problems"] == [{"kind": "anchored_seal_gone", "seal": 3, "became": "replaced"}]


def test_an_anchor_that_was_changed_proves_nothing(db, world, sealed):
    anchor = make_anchor(db, world.workspace)
    db.rollback()
    anchor["chains"][0]["number"] = 2
    report = _check(world, anchor)
    assert report["problem_counts"] == {"anchor_altered": 1} and report["anchor"]["signature"] == "altered"


def test_a_closed_workspace_is_not_called_cut_off(db, world, sealed):
    anchor = make_anchor(db, world.workspace)
    close_workspace(db, world.workspace)
    db.commit()
    _force("DELETE FROM workspaces WHERE id = :id", id=world.workspace)
    report = _check(world, anchor)
    assert report["intact"] and report["anchor"]["seal"] == "workspace_closed"
    _force("UPDATE audit_receipts SET signature = NULL WHERE workspace_id = :ws", ws=world.workspace)
    assert _found(world, anchor) == {"anchored_seal_gone": 1}


@pytest.mark.parametrize("given", [
    {}, {"version": "2"}, {"version": "automatos-audit-anchor-1"}, {"version": "automatos-audit-anchor-1", "chains": [1]},
    {"version": "automatos-audit-anchor-1", "chains": [{"workspace_id": "x", "number": 1, "hash": "0"}]},
    {"version": "automatos-audit-anchor-1", "chains": [{"workspace_id": None, "number": True, "hash": "0"}]},
    {"version": "automatos-audit-anchor-1", "chains": [{"workspace_id": None, "number": 2 ** 40, "hash": "0"}]},
    {"version": "automatos-audit-anchor-1", "chains": [{"workspace_id": None, "number": 1, "hash": "0", "x": [[]]}]},
    {"version": "automatos-audit-anchor-1", "chains": [], "key_id": [], "signature": "0"},
    {"version": "automatos-audit-anchor-1", "chains": [], "made_at": [[]], "signature": "0"},
    {"version": "automatos-audit-anchor-1", "chains": [{"workspace_id": str(uuid.uuid4()), "number": 1, "hash": "0"}]},
])
def test_something_else_than_this_workspaces_anchor_is_refused(world, sealed, given):
    with snapshot() as db, pytest.raises(NotAnAnchor):
        check_chain(db, world.workspace, given)


def test_an_old_key_checks_and_a_lost_one_is_said(world, sealed, db, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", ANOTHER)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", KEY)
    AuditService(db).save(world.workspace, world.person, "agent:updated")
    seal_new_rows(db)
    assert _found(world) == {}
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", "")
    assert _found(world) == {"seal_key_unknown": 3, "key_unknown": 6}


def _seal_again(db, world, *row_ids, number, **over):
    """The seal somebody makes who can write anything but has no key."""
    before = db.query(AuditSeal).filter_by(workspace_id=world.workspace, number=number - 1).one_or_none()
    listed = [(row_id, row_hash(_row(db, row_id)), _row(db, row_id)["signature"] is not None) for row_id in row_ids]
    seal = {"workspace_id": world.workspace, "number": number, "created_at": datetime.now(timezone.utc),
            "rows": len(listed), "last_row_id": row_ids[-1], "before_signing": True, "rows_hash": rows_hash(listed),
            "previous_hash": before.hash if before else None, **over}
    db.rollback()
    _force("INSERT INTO audit_seals (workspace_id, number, created_at, rows, last_row_id, before_signing, rows_hash, "
           "previous_hash, hash) VALUES (:workspace_id, :number, :created_at, :rows, :last_row_id, :before_signing, "
           ":rows_hash, :previous_hash, :hash)", **seal, hash=seal_hash(seal))
    for row_id, said, signed in listed:
        _force("INSERT INTO audit_seal_rows (seal_id, row_id, row_hash, signed) SELECT id, :row, :said, :signed "
               "FROM audit_seals WHERE workspace_id = :ws AND number = :n", row=row_id, said=said, signed=signed,
               ws=world.workspace, n=number)


def _not_signed_row(db, world, monkeypatch):
    with monkeypatch.context() as without:
        without.setattr(config, "AUDIT_SIGNING_KEY", "")
        row_id = AuditService(db).save(world.workspace, None, "agent:created").id
        db.rollback()
    return row_id


@pytest.mark.parametrize("age", [timedelta(0), timedelta(days=400)])
def test_an_unsigned_seal_after_a_signed_one_is_found_whatever_its_date(db, world, sealed, monkeypatch, age):
    row_id = _not_signed_row(db, world, monkeypatch)
    _seal_again(db, world, row_id, number=4, created_at=datetime.now(timezone.utc) - age)
    assert _found(world) == {"seal_not_signed": 1}


def test_a_newest_seal_made_again_without_a_row_is_found(db, world, sealed):
    _wipe_seal(world, 3)
    _force("DELETE FROM audit_logs WHERE id = :id", id=sealed[5])
    _seal_again(db, world, sealed[4], number=3, created_at=datetime.now(timezone.utc) - timedelta(days=400))
    assert _found(world) == {"seal_not_signed": 1}


def _wipe_seal(world, number):
    which = "(SELECT id FROM audit_seals WHERE workspace_id = :ws AND number = :n)"
    _force(f"DELETE FROM audit_seal_rows WHERE seal_id IN {which}", ws=world.workspace, n=number)
    _force(f"DELETE FROM audit_seals WHERE id IN {which}", ws=world.workspace, n=number)


@pytest.fixture
def sealed_before(db, world, monkeypatch, signing_is_not_new):
    """Three seals from before there was a key, and the one that began signing. The numbers of the rows."""
    with monkeypatch.context() as without:
        without.setattr(config, "AUDIT_SIGNING_KEY", "")
        ids = []
        for _ in range(3):
            ids.append(AuditService(db).save(world.workspace, world.person, "agent:updated").id)
            seal_new_rows(db)
    with monkeypatch.context() as first_day:
        first_day.setattr(audit_sealing, "signing_is_new", lambda *_: True)
        seal_new_rows(db)
    return ids


_RECEIPT = ("INSERT INTO audit_receipts (id, kind, workspace_id, body, created_at) "
            "VALUES (gen_random_uuid(), :kind, :ws, CAST(:body AS jsonb), '2020-01-01')")


def test_a_log_from_before_the_key_is_intact_and_held_by_the_first_signed_seal(world, sealed_before):
    report = _check(world)
    assert report["intact"], report["problems"]
    assert (report["rows"]["not_signed"], report["seals"]) == (3, {"checked": 4, "not_signed": 3})


def test_an_unsigned_receipt_explains_nothing_once_there_is_a_key(world, sealed_before):
    _force("DELETE FROM audit_logs WHERE id = :id", id=sealed_before[1])
    _force(_RECEIPT, kind="rows_expired", ws=world.workspace, body=json.dumps({"ids": [[1, 2_000_000_000]]}))
    assert _found(world) == {"missing": 1}


def test_seals_from_before_the_key_cannot_be_said_to_have_expired(db, world, sealed_before):
    second = db.query(AuditSeal).filter_by(workspace_id=world.workspace, number=2).one().hash
    db.rollback()
    for number in (1, 2):
        _wipe_seal(world, number)
    _force("DELETE FROM audit_logs WHERE id = ANY(:ids)", ids=sealed_before[:2])
    _force(_RECEIPT, kind="seals_expired", ws=world.workspace, body=json.dumps({"through": 2, "hash": second}))
    assert _found(world) == {"seal_missing": 1}


def test_a_row_from_before_the_key_emptied_without_a_mark_is_found(world, sealed_before):
    _force("UPDATE audit_logs SET user_id = NULL, actor_salt = NULL, actor_erased = true WHERE id = :id", id=sealed_before[0])
    assert _found(world) == {"altered": 1}


def test_a_chain_that_lost_every_signed_seal_is_found(db, world, sealed_before):
    _wipe_seal(world, 4)
    assert _found(world) == {"seal_not_signed": 3}


def test_an_erasure_from_before_the_key_stays_good(db, world, monkeypatch):
    with monkeypatch.context() as without:
        without.setattr(config, "AUDIT_SIGNING_KEY", "")
        AuditService(db).save(world.workspace, world.person, "agent:updated")
        db.add(AuditLog(workspace_id=world.workspace, action="agent:updated", created_at=datetime(2020, 1, 1)))
        db.commit()
        seal_new_rows(db, every_row=True)
        erase_person(db, world.person)
        db.commit()
        sweep_expired_audit_logs(db)
        assert _found(world) == {}
    seal_new_rows(db, every_row=True)
    report = _check(world)
    assert report["intact"], report["problems"]
    assert (report["rows"]["expired"], report["rows"]["erased"]) == (1, 1)


def test_a_receipt_whose_key_is_gone_is_said_once(db, world, monkeypatch, signing_is_not_new):
    for _ in range(3):
        db.add(AuditLog(workspace_id=world.workspace, action="agent:updated", created_at=datetime(2020, 1, 1)))
    db.commit()
    seal_new_rows(db, every_row=True)
    sweep_expired_audit_logs(db)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", ANOTHER)
    found = _found(world)
    assert found["receipt_key_unknown"] == 1 and "missing" not in found


@pytest.mark.parametrize("kind", ["rows_expired", "seals_expired"])
@pytest.mark.parametrize("body", [{}, {"ids": 1, "through": "x"}, {"ids": [1, ["a", 2], [None]], "through": 1}, [1]])
def test_a_receipt_that_somebody_made_up_does_not_stop_the_check(db, world, monkeypatch, kind, body):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    row_id = AuditService(db).save(world.workspace, None, "agent:updated").id
    seal_new_rows(db)
    _force(_RECEIPT, kind=kind, ws=world.workspace, body=json.dumps(body))
    _force("DELETE FROM audit_logs WHERE id = :id", id=row_id)
    assert _found(world)["missing"] == 1


def test_an_anchor_without_a_key_knows_what_expired_and_what_was_closed(db, world, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    AuditService(db).save(world.workspace, None, "agent:updated")
    seal_new_rows(db)
    anchor = make_anchor(db, world.workspace)
    assert _check(world, anchor)["anchor"]["seal"] == "here"
    close_workspace(db, world.workspace)
    db.commit()
    _force("DELETE FROM workspaces WHERE id = :id", id=world.workspace)
    report = _check(world, anchor)
    assert report["intact"] and report["anchor"]["seal"] == "workspace_closed"


def test_few_logs_are_checked_at_once(world, sealed, monkeypatch):
    monkeypatch.setattr("services.audit_check.CHECKS_AT_ONCE", 1)
    with committed_world() as other, snapshot() as first, snapshot() as second:
        check_chain(first, world.workspace)
        with pytest.raises(CheckRunning, match="other audit logs"):
            check_chain(second, other.workspace)


def test_without_a_key_seals_still_show_a_change(db, world, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    ids = [AuditService(db).save(world.workspace, world.person, "agent:updated").id for _ in range(3)]
    seal_new_rows(db)
    erase_person(db, world.person)
    db.commit()
    report = _check(world)
    assert (report["intact"], report["signing"], report["rows"]["not_signed"], report["rows"]["erased"]) == (True, False, 4, 3)  # and the row that says so
    _force("DELETE FROM audit_logs WHERE id = :id", id=ids[0])
    _force("UPDATE audit_logs SET action = 'agent:deleted' WHERE id = :id", id=ids[1])
    assert _found(world) == {"missing": 1, "altered": 1}


def test_rows_lost_to_retention_without_a_key_are_expired(db, world, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    db.add(AuditLog(workspace_id=world.workspace, action="agent:updated", created_at=datetime(2020, 1, 1)))
    db.commit()
    seal_new_rows(db, every_row=True)
    sweep_expired_audit_logs(db)
    assert _found(world) == {} and _check(world)["rows"]["expired"] == 1


def test_many_problems_are_counted_and_the_first_are_listed(db, world, sealed, monkeypatch):
    monkeypatch.setattr("services.audit_check.MAX_LISTED", 2)
    monkeypatch.setattr("services.audit_check._ROWS_AT_ONCE", 1)  # and a group for each seal gives the same answer
    remove_audit_rows(db, "workspace_id = CAST(:ws AS uuid)", ws=world.workspace)
    db.commit()
    report = _check(world)
    assert report["problem_counts"] == {"missing": 6} and len(report["problems"]) == 2


def test_one_check_of_a_log_at_a_time(world, sealed):
    with snapshot() as first, snapshot() as second:
        assert check_chain(first, world.workspace).as_dict()["intact"]
        with pytest.raises(CheckRunning):
            check_chain(second, world.workspace)


def test_an_admin_checks_their_own_log_and_leaves_a_row(world, sealed):
    from api.governance_audit import router

    with committed_world() as other:
        client = signed_in_api(as_person(world), router, sign_in=require_workspace_admin)
        anchor = client.get("/api/v1/governance/audit/anchor").json()
        assert [chain["workspace_id"] for chain in anchor["chains"]] == [world.workspace]
        answer = client.post("/api/v1/governance/audit/verify", json={"anchor": anchor})
        assert answer.status_code == 200 and answer.json()["intact"] and answer.json()["workspace_id"] == world.workspace
        assert client.post("/api/v1/governance/audit/verify").json()["anchor"] is None
        anchor["chains"][0]["workspace_id"] = other.workspace
        assert client.post("/api/v1/governance/audit/verify", json={"anchor": anchor}).status_code == 422
    first, second = rows(world.workspace, "audit:checked")
    assert first.details == {"intact": True, "problems": {}, "rows": 6, "last_seal": 3, "with_anchor": True, "signing": True}
    assert first.user_id == world.person and second.details["with_anchor"] is False


def test_the_operator_checks_every_log_from_the_command_line(db, world, sealed, tmp_path, capsys, caplog):
    saved = tmp_path / "anchor.json"
    assert check_audit_log.main(["--workspace", world.workspace, "--save-anchor", str(saved)]) == 0
    assert world.workspace in {chain["workspace_id"] for chain in json.loads(saved.read_text())["chains"]}
    assert check_audit_log.main(["--workspace", world.workspace, "--save-anchor", str(saved)]) == 2  # never over an old one
    _wipe(world)
    assert check_audit_log.main(["--workspace", world.workspace]) == 0
    capsys.readouterr()
    assert check_audit_log.main(["--anchor", str(saved), "--json"]) == 1  # it names a log that is wholly gone
    (gone,) = [r for r in json.loads(capsys.readouterr().out) if r["workspace_id"] == world.workspace]
    assert gone["problem_counts"] == {"anchored_seal_gone": 1}
    assert check_audit_log.main(["--anchor", str(saved), "--workspace", world.workspace.upper()]) == 1
    for given in ("{}", "null", "[", '{"version": "automatos-audit-anchor-1", "chains": [], "key_id": [], "signature": ""}'):
        saved.write_text(given)
        assert check_audit_log.main(["--anchor", str(saved)]) == 2
        assert "could not check" in caplog.text
        caplog.clear()


def test_the_operators_check_says_when_it_could_not_look(db, world, sealed, monkeypatch, tmp_path, capsys):
    with snapshot() as busy:
        check_chain(busy, world.workspace)
        assert check_audit_log.main(["--workspace", world.workspace]) == 2
    assert "being checked already" in capsys.readouterr().err
    saved = tmp_path / "anchor.json"
    saved.write_text(json.dumps({**make_anchor(db, world.workspace), "chains": []}))
    db.rollback()
    assert check_audit_log.main(["--workspace", world.workspace, "--anchor", str(saved)]) == 2  # it names another log
    monkeypatch.setattr("services.audit_check.check_chain", lambda *_: 1 / 0)
    assert check_audit_log.main(["--workspace", world.workspace]) == 2


def test_one_log_is_read_by_index(db, world, sealed):
    db.execute(text("SET LOCAL enable_seqscan = off"))
    for workspace in (world.workspace, None):
        seals = db.query(AuditSeal).filter(in_chain(workspace)).order_by(AuditSeal.number)
        said = str(seals.statement.compile(dialect=engine.dialect, compile_kwargs={"literal_binds": True}))
        assert "ux_audit_seals_place" in "\n".join(db.execute(text("EXPLAIN " + said.replace(":", "\\:"))).scalars())
        plan = db.execute(text(f"EXPLAIN {audit_check._UNSEALED_ROWS.text}"), {"ws": workspace}).scalars()
        assert "Seq Scan on audit_logs" not in "\n".join(plan)


# --- the app's own jobs hold the key: they must not sign for what somebody changed ---------------------------------

_EMPTIED = "user_id = NULL, ip_address = NULL, user_agent = NULL, actor_salt = NULL, actor_erased = true"


def _run_every_job(db):
    """As the app does within a day."""
    for every_row in (False, True):
        try:
            seal_new_rows(db, every_row=every_row)
        except audit_sealing.NotAllSealed:
            pass
    sweep_expired_audit_logs(db)
    tidy(db, now=datetime.now(timezone.utc) + timedelta(days=2))


def _made_to_look_older_than_the_key(db, world, ids):
    """The chain taken away, and one seal without a signature put in its place."""
    rows_ = [_row(db, row_id) for row_id in ids]
    listed = [(row["id"], row_hash(row), row["signature"] is not None) for row in rows_]
    seal = {"workspace_id": world.workspace, "number": 1, "created_at": datetime.now(timezone.utc), "rows": len(listed),
            "last_row_id": ids[-1], "before_signing": False, "rows_hash": rows_hash(listed), "previous_hash": None}
    db.rollback()
    for number in (1, 2, 3):
        _wipe_seal(world, number)
    _force("INSERT INTO audit_seals (workspace_id, number, created_at, rows, last_row_id, before_signing, rows_hash, hash) VALUES "
           "(:workspace_id, :number, :created_at, :rows, :last_row_id, :before_signing, :rows_hash, :hash)",
           **{k: v for k, v in seal.items() if k != "previous_hash"}, hash=seal_hash(seal))
    for row_id, said, signed in listed:
        _force("INSERT INTO audit_seal_rows (seal_id, row_id, row_hash, signed) SELECT id, :r, :h, :s FROM audit_seals "
               "WHERE workspace_id = :ws", r=row_id, h=said, s=signed, ws=world.workspace)


def test_the_jobs_do_not_sign_for_a_chain_made_anew(db, world, sealed):
    _force(f"UPDATE audit_logs SET {_EMPTIED} WHERE id = :id", id=sealed[0])
    _force("DELETE FROM audit_logs WHERE id = :id", id=sealed[3])
    _force(_RECEIPT, kind="rows_expired", ws=world.workspace, body=json.dumps({"ids": [[sealed[3], sealed[3]]]}))
    _made_to_look_older_than_the_key(db, world, [each for each in sealed if each != sealed[3]])
    _run_every_job(db)
    found = _found(world)
    assert found["seal_not_signed"] == 1 and found["altered"] >= 1


def test_the_jobs_do_not_sign_for_a_row_given_an_old_date(db, world, sealed):
    _force("UPDATE audit_logs SET created_at = '2000-01-01' WHERE id = :id", id=sealed[3])
    _run_every_job(db)
    assert _found(world) == {"altered": 1}


def test_an_anchor_shows_that_signatures_were_taken_away(db, world, sealed):
    """And the whole install made to look as if it never had a key: then signing begins again."""
    anchor = json.loads(json.dumps(make_anchor(db, world.workspace)))
    db.rollback()
    _force(f"UPDATE audit_logs SET {_EMPTIED} WHERE id = :id", id=sealed[0])
    _force("UPDATE audit_seals SET signature = NULL, key_id = NULL")
    _run_every_job(db)
    found = _found(world, anchor)
    assert found["anchored_seal_gone"] == 1 and found["altered"] == 1


def test_a_workspace_taken_out_and_put_back_is_found(db, world, sealed):
    """The daily tidying removed its log, as it should for one that is gone."""
    anchor = json.loads(json.dumps(make_anchor(db, world.workspace)))
    db.rollback()
    _force("DELETE FROM workspaces WHERE id = :id", id=world.workspace)
    _run_every_job(db)
    assert _check(world, anchor)["anchor"]["seal"] == "workspace_closed" and _check(world, anchor)["intact"]
    _force("INSERT INTO workspaces (id, name, slug) VALUES (:id, 'back', :slug)", id=world.workspace, slug=world.workspace)
    assert _found(world, anchor)["workspace_closed_but_here"] == 1
    with snapshot() as every:
        assert world.workspace in audit_check.chains(every)


def test_a_worker_without_the_key_cannot_make_a_good_log_look_altered(db, world, sealed_before, monkeypatch):
    with monkeypatch.context() as without:
        without.setattr(config, "AUDIT_SIGNING_KEY", "")
        with pytest.raises(NoKey):
            erase_person(db, world.person)
        db.rollback()
    assert _found(world) == {}
    erase_person(db, world.person)
    db.commit()
    assert _found(world) == {} and _check(world)["rows"]["erased"] == 3


def test_a_made_up_seal_does_not_give_time_to_delete_new_rows(db, world, sealed):
    _force("INSERT INTO audit_seals (workspace_id, number, created_at, rows, last_row_id, before_signing, rows_hash, hash) "
           "VALUES (gen_random_uuid(), 1, now() - interval '2 days', 0, 1000000000, false, '0', '0')")
    new = AuditService(db).save(world.workspace, world.person, "agent:updated").id
    seal_new_rows(db)
    _force("DELETE FROM audit_logs WHERE id = :id", id=new)
    assert _found(world) == {"missing": 1}
